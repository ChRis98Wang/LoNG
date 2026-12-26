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


def rollout_update(shift, minibatches=2):
    t, n = 2, 5
    model = LoNG(hidden=32, initial_std=1.0, use_risk_field=True)
    obs = observations(t, n)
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

    optimizer.register_step_post_hook(change_mean)
    cfg = PPOConfig(epochs=2, minibatches=minibatches, target_kl=0.03)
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
    assert stats["optimizer_steps"] == 1 and stats["optimizer_steps_planned"] == 4
    # tensor_split uses three environments first, two second. Only the first contributes.
    assert stats["accepted_samples"] == 6 and stats["effective_epochs"] == 0.6
    assert model.policy_head[-1].bias[0].item() == pytest.approx(1.0)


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

    class Sim:
        curriculum = train.Curriculum(64, 0.65, 0.2)

        def reset(self):
            return {k: v[0] for k, v in observations(1, 4).items()}

        def step(self, _action):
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
    summary = Log(path).report(100, {"effective_epochs"})["summary"]
    assert summary["lr"] == 2e-5 and summary["coverage"] == 1
    assert summary["profile_env_ms_n"] == 1 and summary["iteration"] == 2
    assert summary["samples"] == summary["accepted_samples"] == 24
