"""Counterexamples for the Park-only objective, without an Isaac application."""

from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.park_reward import park_rate
from long_t1.isaac.precision_train import STAGES, parse, settings
from long_t1.isaac.task import DT

GAMMA = 0.997


def test_only_park_requests_the_new_objective():
    for stage in STAGES:
        cfg = settings(parse(["--root", "unused", "--stage", stage]))
        assert (cfg.get("park_reward") == "park-v4") == (stage == "park")
        if stage == "park":
            assert cfg["ppo"]["gamma"][1] == GAMMA


def batch(distance, vx=0.0):
    d = torch.as_tensor(distance, dtype=torch.float32)
    zero = torch.zeros_like(d)
    v = zero + torch.as_tensor(vx)
    ticks = zero.long()
    return SimpleNamespace(
        task={"pos_tol_m": 0.14, "yaw_tol_rad": 0.10},
        distance=d,
        previous_distance=d + v * DT,
        pos=torch.stack((1.0 - d, zero, zero), 1),
        goals=torch.stack((zero + 1.0, zero, zero), 1),
        heading=zero.clone(),
        angular=torch.stack((zero, zero, zero), 1),
        planar_velocity=torch.stack((v, zero), 1),
        speed=v.abs(),
        failed=zero.bool(),
        success=zero.bool(),
        settled=zero.bool(),
        hold=ticks.clone(),
        prior_hold=ticks.clone(),
        hold_ticks=100,
        episode_length_buf=ticks + 100,
        limit=ticks + 1000,
    )


def test_walk_beats_wait_reverse_sprint_and_false_progress():
    s = batch([0.8] * 6, [0.25, 0, -0.25, 0.7, 0.25, 0.25])
    s.previous_distance[4] = s.distance[4]  # velocity alone does not earn progress
    s.failed[5] = True
    walk, idle, reverse, sprint, stationary, fall = park_rate(s, GAMMA)
    assert walk == pytest.approx(1.5, abs=1e-5)
    assert walk > sprint > idle > reverse
    assert idle == stationary == fall < 0


def test_off_center_goal_and_rotation_use_lane_frame():
    s = batch([0.6] * 5, 0.25)
    s.pos[1, 1] = 0.18
    s.pos[1, 0] = 1 - (0.6**2 - 0.18**2) ** 0.5
    s.planar_velocity[1] = (s.goals[1, :2] - s.pos[1, :2]) * (0.25 / 0.6)
    s.heading[2] = 0.35
    s.planar_velocity[3] = torch.tensor([0.0, 0.25])
    unit = torch.tensor([0.96, 0.28])
    s.goals[4, :2], s.pos[4, :2], s.planar_velocity[4] = unit, 0.4 * unit, 0.25 * unit
    ideal, offset, yaw, sideways, rotated = park_rate(s, GAMMA)
    assert ideal > max(offset, yaw, sideways)
    torch.testing.assert_close(ideal, rotated)


def test_brake_then_stop_without_paying_to_pass_through_center():
    s = batch([0.14, 0.14, 0.0, 0.0, 0.0, 0.0], [0.09, 0.25, 0, 0.25, 0, 0])
    s.angular[4, 2] = 0.4
    s.heading[5] = 0.15
    brake, race, rest, overshoot, spin, misaligned = park_rate(s, GAMMA)
    assert brake > race and brake > 0
    assert rest == 0 and max(overshoot, spin, misaligned) < rest


def test_fast_retreat_pays_for_every_slow_advance():
    d = torch.tensor([0.8, 0.795, 0.790, 0.785, 0.78, 0.8])
    s = batch(d[1:], (d[:-1] - d[1:]) / DT)
    reward = DT * park_rate(s, GAMMA)
    assert (reward[:-1] > 0).all() and reward.sum() <= 0


@pytest.mark.parametrize("outcome", ["broken", "failed", "timeout", "success"])
def test_discounted_hold_only_pays_completed_dwell(outcome):
    s = batch([0.05] * 100)
    s.prior_hold = torch.arange(100)
    s.hold = s.prior_hold + 1
    if outcome == "broken":
        s.hold[-1] = 0
    elif outcome == "failed":
        s.failed[-1] = True
    elif outcome == "timeout":
        s.episode_length_buf[-1] = s.limit[-1]
    else:
        s.settled[-1] = s.success[-1] = True
        s.episode_length_buf[-1] = s.limit[-1]
    discounted = (DT * park_rate(s, GAMMA) * GAMMA**s.prior_hold).sum()
    expected = 3.0 * GAMMA**100 + GAMMA**99 if outcome == "success" else 0.0
    assert discounted == pytest.approx(expected, abs=2e-5)


def test_cannot_farm_progress_by_recrossing_a_paid_segment():
    s = batch([0.8] * 3, 0.25)
    s.park_best = torch.tensor([float("inf"), 0.79, 0.802])
    first, repeated, partial = park_rate(s, GAMMA)
    assert first > partial > 0 and repeated <= 0


def test_walk_rewards_recovery_without_an_oscillation_or_sprint_bonus():
    s = batch([0.8] * 8, [0.25, 0.0, -0.25, 0.7, 0.25, 0.25, 0.25, 0.25])
    s.park_best = torch.full_like(s.distance, 0.7)
    s.failed[4] = True
    s.heading[5] = 0.4
    s.pos[6, 1] = 0.2
    mask = torch.tensor([True] * 7 + [False])
    forward, wait, reverse, sprint, fall, yaw, drift, brake = park_rate(
        s, GAMMA, walking=mask
    )
    assert forward > max(wait, sprint, fall, yaw, drift)
    assert forward > 0 and wait < 0 and reverse < wait and fall <= 0
    assert forward + reverse <= 1e-5
    assert brake == park_rate(s, GAMMA)[-1] <= 0
    d = torch.tensor([0.8, 0.795, 0.790, 0.785, 0.78, 0.8])
    s = batch(d[1:], (d[:-1] - d[1:]) / DT)
    assert park_rate(s, GAMMA, walking=~s.failed).sum() <= 0


def test_walk_gets_no_hold_bonus_on_swapping_lanes():
    s = batch([0.0, 0.0])
    s.prior_hold[:] = 99
    s.hold[:] = 100
    s.success[:] = s.settled[:] = True
    walk, stop = park_rate(s, GAMMA, walking=torch.tensor([True, False]))
    assert walk == 0 and stop == park_rate(s, GAMMA)[1] > 0
