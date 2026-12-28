"""Guard action sampling, target pairing, first-episode boundaries and stop timing."""

import json
from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.park_probe import BrakeProbe, ProbeCourse, probe_config
from long_t1.isaac.precision_control import BRAKE_CONTROL, parking_control
from long_t1.isaac.task import goal_features
from long_t1.model import LoNG


def test_locked_to_saved_controller():
    cfg = {"park_reward": "park-v3", "gru_odom": {"gain": 0}}
    assert probe_config(cfg, "mean", "clean", None, None, None) == ("v3", 0)
    for version, gain in (("v4", None), (None, 1)):
        with pytest.raises(ValueError):
            probe_config(cfg, "sample", "clean", version, gain, "x")
    with pytest.raises(ValueError):
        probe_config(cfg, "mean", "checkpoint", None, None, None)
    cfg["park_reward"] = "park-v4"
    with pytest.raises(ValueError):
        probe_config(cfg, "mean", "clean", None, None, None)
    cfg.update(park_control=BRAKE_CONTROL, gru_odom={"gain": 1})
    assert probe_config(cfg, "sample", "checkpoint", None, None, "x") == ("v4", 1)


def test_clean_reference_replays_exact_draws_without_perturbation(tmp_path):
    levels = torch.zeros(2, dtype=torch.long)
    clean = ProbeCourse(levels, None, 3029, 2750)
    x, yaw = clean.brake_goals(torch.tensor([0.0, 1.0]), torch.tensor([-1.0, 1.0]))
    rows = [
        {
            "env": i,
            "park_phase": "brake",
            "goal_x_m": x[i].item(),
            "goal_y_m": (x[i] * yaw[i].tan()).item(),
            "goal_yaw_rad": yaw[i].item(),
        }
        for i in [1, 0]
    ]
    data = {
        "iteration": 2750,
        "seed": 3029,
        "summary": {"park_probe": "mean"},
        "isaac": {"evaluation_dr": "clean"},
        "episodes": rows,
    }
    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps(data))
    for seed, it in ((0, 2750), (3029, 1620)):
        with pytest.raises(ValueError):
            ProbeCourse(levels, ref, seed, it)
    paired = ProbeCourse(levels, ref, 3029, 2750)
    with pytest.raises(RuntimeError):
        paired.brake_goals(torch.zeros(1), torch.zeros(1))
    actual = paired.brake_goals(torch.rand(2), torch.rand(2))
    assert torch.equal(x, actual[0]) and torch.equal(yaw, actual[1])
    assert paired.brake_goals(torch.zeros(1), torch.zeros(1))[
        0
    ].item() == pytest.approx(0.65)
    rows[0]["goal_x_m"] = 0.21
    ref.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ProbeCourse(levels, ref, 3029, 2750)


def test_same_ppo_normal_without_touching_global_stream():
    log_std = torch.linspace(-9, 4, 12)
    probe = BrakeProbe(log_std, "sample", 4, 7)
    replica = BrakeProbe(log_std, "sample", 4, 7)
    mean = torch.randn(4, 12)
    before = torch.random.get_rng_state()
    assert BrakeProbe(log_std, "mean", 4, 7).action(mean) is mean
    action = probe.action(mean)
    torch.testing.assert_close(replica.action(mean), action)
    assert not torch.equal(action, probe.action(mean))
    assert torch.equal(before, torch.random.get_rng_state())
    dist = LoNG._output(SimpleNamespace(log_std=log_std), mean, None, None).dist
    torch.testing.assert_close(probe.std.expand_as(mean), dist.stddev)
    assert action.abs().max() > 1  # clipping belongs to the simulator


@pytest.mark.parametrize("control", [None, BRAKE_CONTROL])
def test_stop_before_entry_and_lane_reset_are_observed_at_same_tick(control):
    probe = BrakeProbe(torch.zeros(12), "mean", 2, 7)
    s = SimpleNamespace(
        task={"pos_tol_m": 0.14, "yaw_tol_rad": 0.1},
        parked=torch.zeros(2, dtype=torch.bool),
        park_control=control,
        distance=torch.tensor([0.41, 0.16]),
    )
    goal = goal_features(torch.tensor([[0.41, 0.0], [0.09, 0.0]]), torch.zeros(2))
    probe.observe(s, goal)
    probe.active[0] = False  # this lane has reset, new readings must not count
    s.distance = torch.tensor([0.04, 0.136])
    probe.tick = 600
    probe.observe(s, goal.flip(0))
    s.distance[1] = 0.09
    probe.observe(s, goal)
    rows = [
        {"reason": "failure", "duration_s": 0.02},
        {"reason": "timeout", "duration_s": 14.0, "distance_m": 0.20},
    ]
    probe.finish(rows)
    assert rows[0]["estimated_min_m"] == pytest.approx(0.41)
    assert rows[0]["first_lock_true_m"] is rows[0]["last_2s_progress_m"] is None
    assert rows[0]["lock_ticks"] == rows[0]["true_brake_ticks"] == 0
    assert rows[1]["first_lock_true_m"] == pytest.approx(0.16)
    assert rows[1]["lock_ticks"] == 2 and rows[1]["lock_outside_ticks"] == 1
    assert rows[1]["last_2s_progress_m"] == pytest.approx(-0.064)


def test_no_change_of_clock_before_estimated_brake_band():
    goal = goal_features(
        torch.tensor([[0.4001, 0], [0.6, 0], [0.9, 0.20]]),
        torch.tensor([0.0, 0.35, 2.0]),
    )
    parked = torch.tensor([True, False, False])
    for control in (None, BRAKE_CONTROL):
        stop, clock = parking_control(goal, parked, 0.14, 0.10, control)
        assert not stop.any() and (clock == 1).all()
