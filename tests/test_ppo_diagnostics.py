"""Check PPO diagnostics on short recurrent rollouts with an exactly known policy shift."""

import json
import math

import pytest
import torch

from long_t1.model import LoNG
from long_t1.ppo import PPOConfig, update


@pytest.fixture(autouse=True)
def cpu_seed():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            yield
    finally:
        torch.set_num_threads(threads)


def observations(t, n):
    shapes = {
        "proprio": (47,),
        "goal": (5,),
        "phase": (8,),
        "timing": (2,),
        "grid": (2, 40, 30),
        "terrain": (1, 40, 30),
        "contact": (4,),
        "wide": (1, 32, 32),
        "remaining": (1,),
        "feet": (4, 36),
        "hazard": (1, 40, 30),
    }
    obs = {k: torch.zeros(t, n, *shape) for k, shape in shapes.items()}
    obs["proprio"][..., 8] = -1
    return obs


def rollout_update(
    shift, minibatches=2, std_scale=1.0, snapshot=True, risk_weight=0.25, geometry_weight=1.0
):
    t, n = 2, 5
    model = LoNG(hidden=32, initial_std=1.0, use_risk_field=True)
    model.risk_field.enabled = risk_weight > 0
    obs = observations(t, n)
    obs["hazard"].fill_(0.08)
    obs["hazard"][..., 0, :27, 5:25] = 0.015
    obs["hazard"][..., 0, 0, 5] = 0.016
    initial = model.initial_state(n)
    done = torch.zeros(t, n, dtype=torch.bool)
    done[0] = True
    with torch.no_grad():
        out, _, _ = model.sequence(obs, initial, done)
        actions = out.mean
        logp = out.dist.log_prob(actions)

    # Isolate one deterministic change in a unit-variance Gaussian per accepted step.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    @torch.no_grad()
    def change_mean(*_):
        model.policy_head[-1].bias[0].add_(shift)
        model.log_std[0].add_(math.log(std_scale))

    optimizer.register_step_post_hook(change_mean)
    cfg = PPOConfig(
        epochs=2, minibatches=minibatches, target_kl=0.03, risk_field=risk_weight
    )
    trace = {"old_mean": out.mean, "old_std": out.dist.stddev[0, 0]} if snapshot else {}
    stats = update(
        model,
        optimizer,
        obs,
        initial,
        actions,
        logp,
        out.value,
        torch.ones_like(out.value),
        torch.zeros_like(out.value),
        done,
        done,
        cfg,
        geometry_weight=geometry_weight,
        **trace,
    )
    json.dumps(stats, allow_nan=False)
    return model, stats


def test_rejected_kl_is_separate_from_accepted_stats():
    model, stats = rollout_update(1.0)
    assert model._seq_risk_logits is None
    assert stats["risk_head_grad_norm"] > 0
    assert stats["kl_stop"] and stats["stop_kl"] == pytest.approx(
        math.exp(-0.5) - 0.5, abs=2e-6
    )
    assert stats["first_kl"] == stats["last_accepted_kl"] == stats["approx_kl"] == 0.0
    assert 0 <= stats["first_exact_kl"] < 1e-9
    assert stats["stop_exact_kl"] == pytest.approx(0.5)
    assert stats["stop_kl_top_share"] == pytest.approx(0.25)
    assert stats["optimizer_steps"] == 1 and stats["optimizer_steps_planned"] == 4
    # tensor_split uses three environments first, two second. Only the first contributes.
    assert stats["accepted_samples"] == 6 and stats["effective_epochs"] == 0.6
    assert model.policy_head[-1].bias[0].item() == pytest.approx(1.0)


def test_exact_kl_direction_uses_the_rollout_scale():
    _, stats = rollout_update(1.0, std_scale=2.0)
    # KL(N(0,1) || N(1,4)) = log(2) - 1/4. The reverse KL differs.
    assert stats["stop_exact_kl"] == pytest.approx(math.log(2) - 0.25)
    assert stats["policy_std_min"] == 1.0


def test_logging_does_not_change_rng_or_updates():
    state = torch.random.get_rng_state()
    expected, before = rollout_update(0.2, snapshot=False)
    expected_rng = torch.random.get_rng_state()
    assert "first_exact_kl" not in before
    torch.random.set_rng_state(state)
    actual, after = rollout_update(0.2)
    assert torch.equal(expected_rng, torch.random.get_rng_state())
    assert all(before[k] == after[k] for k in before)
    for x, y in zip(expected.parameters(), actual.parameters()):
        assert torch.equal(x, y)
        if x.grad is not None:
            assert torch.equal(x.grad, y.grad)


def test_occupancy_uses_supervised_crop_and_strict_threshold():
    _, stats = rollout_update(1.0)
    assert stats["hazard_positive_fraction"] == pytest.approx(1 / (27 * 20))
    _, disabled = rollout_update(1.0, risk_weight=0.0)
    assert "hazard_positive_fraction" not in disabled


def test_full_epochs_and_last_accepted_kl():
    _, stats = rollout_update(0.2)
    assert not stats["kl_stop"] and stats.get("stop_kl") is None
    assert stats["epochs"] == stats["minibatches"] == 2 and stats["target_kl"] == 0.03
    assert stats["optimizer_steps"] == stats["optimizer_steps_planned"] == 4
    assert stats["accepted_samples"] == 20 and stats["effective_epochs"] == 2.0
    assert stats["first_kl"] == 0.0
    assert stats["last_accepted_kl"] == pytest.approx(math.exp(-0.18) - 0.82, abs=2e-6)
    assert 0 < stats["approx_kl"] < stats["last_accepted_kl"]


def test_oversized_minibatch_count_uses_nonempty_splits():
    _, stats = rollout_update(0.0, minibatches=8)
    assert stats["minibatches"] == 5
    assert stats["optimizer_steps"] == stats["optimizer_steps_planned"] == 10
    assert stats["accepted_samples"] == 20 and stats["effective_epochs"] == 2.0


def test_cpu_training_metrics_reach_monitor(tmp_path, monkeypatch):
    from long_t1 import train
    from long_t1.rollout_timing import section
    from scripts.monitor_long import Log

    seen_actions = []

    class Sim:
        curriculum = train.Curriculum(64, 0.65, 0.2)

        def reset(self):
            return {k: v[0] for k, v in observations(1, 4).items()}

        def step(self, _action):
            seen_actions.append(_action.clone())
            with section("tof"):
                obs = self.reset()
            flags = torch.zeros(4, dtype=torch.bool)
            return obs, torch.ones(4, 2), flags, flags, []

    monkeypatch.setenv("LONG_PROFILE_EVERY", "2")
    cfg = train.load_config()
    cfg["backend"] = "mujoco"
    cfg["train"].update(
        num_envs=4, steps=3, iterations=2, epochs=1, minibatches=2, hidden=32
    )
    model = LoNG(hidden=32, initial_std=1.0, use_risk_field=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    train.run(
        Sim(),
        cfg,
        model,
        optimizer,
        PPOConfig(epochs=1, minibatches=2),
        tmp_path,
        0,
        None,
    )
    path = tmp_path / "metrics.jsonl"
    first, last = [json.loads(line) for line in path.read_text().splitlines()]
    assert (
        "profile_env_ms" not in first
        and last["profile_env_ms"] >= last["profile_tof_ms"]
    )
    assert last["profile_policy_ms"] > 0 and last["stop_kl"] is None
    assert first["policy_std_min"] == 1.0 and first["first_exact_kl"] < 1e-9
    assert (
        first["raw_action_saturation"]
        == (torch.stack(seen_actions[:3]).abs() >= 1).float().mean().item()
    )
    assert first["stop_kl_top_share"] is None and first["stop_exact_kl"] is None
    summary = Log(path).report(100, {"effective_epochs"})["summary"]
    assert summary["lr"] == 2e-5 and summary["coverage"] == 1
    assert summary["profile_env_ms_n"] == 1 and summary["iteration"] == 2
    assert summary["samples"] == summary["accepted_samples"] == 24


def test_empty_stage_disables_geometry_loss_without_disabling_the_model():
    model, stats = rollout_update(0.0, geometry_weight=0.0)
    assert model.risk_field.enabled
    # The action residual still receives PPO gradients. Only the occupancy
    # predictor is detached from the action path and loses its supervision.
    for layer in (model.risk_field.memory, model.risk_field.shallow):
        assert layer.weight.grad.abs().sum() == 0
        assert layer.bias.grad.abs().sum() == 0
    assert stats["optimizer_steps"] == 4
