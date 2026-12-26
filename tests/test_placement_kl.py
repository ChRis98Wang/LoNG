"""PPO replay and rejection telemetry for each placement method, without Isaac Lab."""

import json
import math

import pytest
import torch
from long_t1 import train
from long_t1.model import LoNG
from long_t1.placement import METHODS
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


def observations(n):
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
        "placement_labels": (4, 25, 3),
    }
    obs = {k: torch.zeros(n, *shape) for k, shape in shapes.items()}
    obs["proprio"][:, 8] = -1
    obs["phase"][:, 1::2] = 1
    obs["placement_labels"][..., 1] = 0.05
    return obs


def shifted_update(method, shift, *, snapshot=True, std_scale=1.0, geometry_weight=1.0):
    n = 5
    model = LoNG(hidden=32, initial_std=1.0, placement_method=method)
    obs = {k: torch.stack([v, v]) for k, v in observations(n).items()}
    init = model.initial_state(n)
    done = torch.zeros(2, n, dtype=torch.bool)
    done[0, :2] = True
    with torch.no_grad():
        out, _, _ = model.sequence(obs, init, done)
        actions = out.mean
        logp = out.dist.log_prob(actions)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)

    @torch.no_grad()
    def change_mean(*_):
        model.policy_head[-1].bias[0].add_(shift)
        model.log_std[0].add_(math.log(std_scale))

    optimizer.register_step_post_hook(change_mean)
    cfg = PPOConfig(epochs=2, minibatches=2, risk_field=0.0)
    extra = {"old_mean": out.mean, "old_std": out.dist.stddev[0, 0]} if snapshot else {}
    stats = update(
        model,
        optimizer,
        obs,
        init,
        actions,
        logp,
        out.value,
        torch.ones_like(out.value),
        torch.zeros_like(out.value),
        done,
        done,
        cfg,
        geometry_weight=geometry_weight,
        **extra,
    )
    json.dumps(stats, allow_nan=False)
    return model, stats


@pytest.mark.parametrize("method", METHODS)
def test_rejection_keeps_accepted_metrics_separate(method):
    model, stats = shifted_update(method, 1.0)
    assert model._seq_placement is None
    assert stats["placement_loss"] > 0 and stats["placement_head_grad"] > 0
    assert stats["first_kl"] == stats["last_accepted_kl"] == stats["approx_kl"] == 0
    assert 0 <= stats["first_exact_kl"] < 1e-9
    assert stats["kl_stop"] and stats["stop_kl"] == pytest.approx(math.exp(-0.5) - 0.5, abs=2e-6)
    assert stats["stop_exact_kl"] == pytest.approx(0.5)
    assert stats["stop_kl_top_share"] == pytest.approx(0.25)
    assert stats["optimizer_steps"] == 1 and stats["optimizer_steps_planned"] == 4
    # Uneven environment split. Only 3 environments x 2 ticks reached optimizer.step.
    assert stats["accepted_samples"] == 6 and stats["effective_epochs"] == 0.6
    assert model.policy_head[-1].bias[0].item() == pytest.approx(1.0)


def test_old_to_new_kl_and_rng_neutral_logging():
    state = torch.random.get_rng_state()
    previous, before = shifted_update("direct", 1.0, snapshot=False, std_scale=2.0)
    expected_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(state)
    current, after = shifted_update("direct", 1.0, std_scale=2.0)
    assert after["stop_exact_kl"] == pytest.approx(math.log(2) - 0.25)
    assert after["policy_std_min"] == 1.0
    assert all(before[k] == after[k] for k in before)
    assert torch.equal(expected_rng, torch.random.get_rng_state())
    for prior, new in zip(previous.parameters(), current.parameters(), strict=True):
        assert torch.equal(prior, new)
        if prior.grad is not None:
            assert torch.equal(prior.grad, new.grad)


def test_rollout_snapshot_reaches_metrics_jsonl(tmp_path):
    actions = []

    class Sim:
        curriculum = train.Curriculum(64, 0.65, 0.2)

        def reset(self):
            return observations(4)

        def step(self, action):
            actions.append(action.clone())
            flags = torch.zeros(4, dtype=torch.bool)
            return self.reset(), torch.ones(4, 2), flags, flags, []

    cfg = train.load_config()
    cfg["backend"] = "mujoco"
    cfg["train"].update(device="cpu", num_envs=4, steps=3, iterations=1, epochs=2, minibatches=2, hidden=32)
    model = LoNG(hidden=32, initial_std=1.0, placement_method="direct")
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    ppo = PPOConfig(epochs=2, minibatches=2, risk_field=0)
    train.run(Sim(), cfg, model, optimizer, ppo, tmp_path, 0, None)
    stats = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert stats["first_exact_kl"] < 1e-9 and stats["stop_kl"] is None
    assert stats["stop_exact_kl"] is None and stats["stop_kl_top_share"] is None
    assert stats["samples"] == 12 and stats["accepted_samples"] == 24
    assert stats["effective_epochs"] == 2 and stats["optimizer_steps"] == 4
    assert stats["lr"] == 2e-5 and stats["num_envs"] == 4 and stats["steps"] == 3
    assert stats["raw_action_saturation"] == (torch.stack(actions).abs() >= 1).float().mean().item()


@pytest.mark.parametrize("method", METHODS)
def test_empty_stage_suppresses_constant_label_gradient(method):
    model, stats = shifted_update(method, 0.0, geometry_weight=0.0)
    assert stats["placement_head_grad"] == 0
    assert model.placement.predict.weight.grad.abs().sum() == 0
    assert stats["optimizer_steps"] == 4
