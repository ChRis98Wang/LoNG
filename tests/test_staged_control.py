"""Tensor contracts for the staged navigation reward and the rollout LR schedule."""

from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.staged import configure, distance_gate, nonfoot_failure, step_rate, tune_lr
from long_t1.isaac.task import DT


def test_only_new_profiles_change_reward_and_optimizer():
    old = {"robot": {}, "train": {}, "toy": {"reward": {"progress_per_m": 1.0}}}
    assert configure(old)["train"] == {} and old["toy"]["reward"]["progress_per_m"] == 1.0
    old["toy"]["curriculum"] = {"staged": True}
    assert configure(old)["train"]["adaptive_kl"]
    assert old["toy"]["reward"]["progress_per_m"] == 0.0


def test_adjust_rate_only_when_first_epoch_aborted_and_respect_bounds():
    train = {"adaptive_kl": True, "lr": 2e-5}
    opt = SimpleNamespace(param_groups=[{"lr": 2e-5}, {"lr": 2e-5}])
    m = dict(kl_stop=True, effective_epochs=1.0, approx_kl=0.001, target_kl=0.03)
    tune_lr(train, opt, m)
    assert m["next_lr"] == 2e-5
    m["effective_epochs"] = 0.25
    tune_lr(train, opt, m)
    assert m["next_lr"] == pytest.approx(1.3e-5)
    assert all(g["lr"] == train["lr"] for g in opt.param_groups)
    for _ in range(20):
        tune_lr(train, opt, m)
    assert train["lr"] == pytest.approx(1e-6)
    m.update(kl_stop=False, effective_epochs=3)
    for _ in range(100):
        tune_lr(train, opt, m)
    assert train["lr"] == 2e-5


def test_gate_follows_short_goal_and_preserves_full_course():
    x = torch.tensor([0.8, 0.63, 3.11, 3.13])
    goal = torch.tensor([0.90, 0.9, 3.27, 3.27])
    assert distance_gate(x, goal, toy=True).tolist() == [True, False, False, True]
    assert distance_gate(x, goal, toy=False).tolist() == [False, False, False, True]


def test_contact_discrimination():
    # Base, shank, sole. Floor contacts on the sole are expected.
    floor = torch.zeros(5, 8, 3, 3)
    floor[:, 0, 2, 2] = 130.0
    floor[1, 0, 1, 2] = 6.0
    residual = torch.zeros_like(floor)
    residual[0, 0, 1, 1] = 6.0
    residual[2, 3, 1, 1] = 61.0
    residual[3, 0, 0, 0] = 6.0
    residual[4, 0, 2, 2] = 95.0
    failed = nonfoot_failure(floor, residual, torch.tensor([0, 1]), 0, 60)
    assert failed.tolist() == [False, True, True, True, False]


def reward(x, speed, hold=0, prior=0, success=False, timeout=False):
    s = SimpleNamespace(
        previous_distance=torch.tensor([x + DT * speed]), distance=torch.tensor([x]),
        goals=torch.tensor([[x, 0.0, 0.0]]), pos=torch.zeros(1, 3),
        planar_velocity=torch.tensor([[speed, 0.0]]), heading=torch.zeros(1), angular=torch.zeros(1, 3),
        hold=torch.tensor([hold]), prior_hold=torch.tensor([prior]), settled=torch.tensor([hold >= 100]),
        success=torch.tensor([success]), task={"pos_tol_m": 0.14},
        limit=torch.tensor([500]), episode_length_buf=torch.tensor([500 if timeout else 250]),
    )
    return DT * step_rate(s).item()


def test_speed_preference_reverses_when_braking():
    assert reward(1.0, 0.25) > reward(1.0, 0.0) > reward(1.0, -0.25)
    assert reward(0.05, 0.0) > reward(0.05, 0.25)
    assert reward(1.0, 0.0) < 0


def test_partial_hold_credit_reverses_on_break_or_timeout():
    acc = 99 * reward(0.05, 0.0, 1, 0)
    assert acc + reward(0.05, 0.0, 0, 99) == pytest.approx(0)
    assert acc + reward(0.05, 0.0, 99, 99, timeout=True) == pytest.approx(0)
    good = reward(0.05, 0.0, 100, 99, success=True, timeout=True)
    disqualified = reward(0.05, 0.0, 100, 99, success=False)
    assert good - disqualified == pytest.approx(1.0)
