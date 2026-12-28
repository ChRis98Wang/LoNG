"""Performance gates must not count peak travel, stale rows or early arrivals."""

import math

import pytest
import torch

from long_t1.isaac.park_course import ParkCourse, record_walk
from long_t1.isaac.precision_course import WINDOW


def episode(phase="walk", **overrides):
    return dict(
        {
            "park_phase": phase,
            "reason": "timeout",
            "duration_s": 5.0,
            "reached": False,
            "settled": False,
            "goal_yaw_rad": 0.0,
            "yaw_error_rad": 0.0,
            "park_end_x_m": 0.66,
            "park_end_y_m": 0.0,
            "park_forward_ok": True,
            "park_forward_m": 0.66,
            "park_lateral_m": 0.0,
            "pose_ticks": 0,
            "moving_in_pose_ticks": 0,
            "longest_hold_s": 0.0,
        },
        **overrides,
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"park_end_x_m": 0.5, "audit_peak_x_m": 1.0},
        {"park_end_x_m": -1.0},
        {"park_end_y_m": -0.151},
        {"yaw_error_rad": -0.201},
        {"reason": "failure"},
        {"duration_s": 4.98},
    ],
)
def test_finish_line_not_peak_or_absolute_distance(bad):
    row = episode(**bad)
    record_walk(row)
    assert not row["park_forward_ok"]


def test_walk_is_relative_to_the_command_not_world_x():
    row = episode(goal_yaw_rad=math.pi / 2, park_end_x_m=0.10, park_end_y_m=0.68)
    record_walk(row)
    assert row["park_forward_ok"]
    assert row["park_forward_m"] == pytest.approx(0.68)
    assert row["park_lateral_m"] == pytest.approx(-0.10)


def test_windows_are_disjoint_per_phase_and_do_not_use_an_iteration_cap():
    c = ParkCourse(torch.zeros(4, dtype=torch.long))
    good = episode()
    failed = episode(reason="failure", park_forward_ok=False)
    for _ in range(3):
        c.update([good] * 450 + [failed] * 62, {"iteration": 49999})
    assert c.phase == "walk" and c.streak == 0
    c.update([good] * (WINDOW - 1), {})
    assert c.streak == 0
    c.update([good], {})
    assert c.streak == 1
    c.update([episode(park_forward_ok=False)] * WINDOW, {})
    assert c.streak == 0
    c.update([good] * (WINDOW * 2), {})
    assert c.phase == "walk" and c.streak == 1
    m = {}
    c.update([good] * WINDOW, m)
    assert m["park_stage_forward"] == 1 and m["park_stage_reach"] == 0
    assert m["park_phase"] == "walk" and m["park_next_phase"] == "brake"
    assert c.phase == "brake" and c.streak == 0
    m = {}
    touched = episode("brake", reached=True)
    assert c.update([good] * WINDOW + [touched], m) == [touched]
    assert m["park_stage_episodes"] == 1 and m["park_excluded_episodes"] == WINDOW
    assert m["park_stage_forward"] is None and m["park_stage_settle"] is None
    assert m["park_moving_pose_fraction"] is None
    c.update([touched] * (WINDOW - 1), {})
    assert c.streak == 0
    parked = episode("brake", reached=True, settled=True, reason="success")
    c.update([parked] * 400 + [episode("brake", reason="failure")] * 112, {})
    assert c.streak == 0
    c.update([parked] * 307 + [touched] * 205, {})
    assert c.streak == 0
    for _ in range(2):
        c.update([parked] * 308 + [touched] * 204, {})
    assert c.phase == "full"
    m = {}
    full = episode("full", pose_ticks=5, moving_in_pose_ticks=2, longest_hold_s=0.04)
    assert c.update([parked] * WINDOW + [full], m) == [full]
    assert m["park_phase"] == "full" and not m["precision_short_goal"]
    assert m["park_pose_rate"] == 1 and m["park_hold_s"] == 0.04
    assert m["park_moving_pose_fraction"] == pytest.approx(0.4)
    assert "park_stage_settle" not in m


def test_park_metadata_and_shadow_metrics_are_separate(tmp_path):
    from long_t1.experiment import record_run
    from long_t1.isaac.precision_course import Readiness
    from long_t1.isaac.precision_train import parse, settings

    cfg = settings(parse(["--stage", "park", "--root", str(tmp_path)]))
    result = record_run(tmp_path, cfg, 0, 200)
    assert result["experiment_id"] == "T1-20261228-BRAKE4"
    assert result["stage"] == "walk"
    assert result["course_profile"] == result["park_reward"] == "park-v4"
    assert result["course_limits"]["walk_forward_rate"] == 0.70
    assert result["course_limits"]["brake_settle_rate"] == 0.60
    assert result["train"]["initial_std"] == 0.16
    gate = Readiness("park")
    metrics = {"odo_n_100": 999, "odo_base_xy_100_m": 0.2, "odo_gru_xy_100_m": 0.1}
    assert not gate.update([], metrics)
    assert not gate.window["odo_n"] and metrics["odo_n_100"] == 999
    assert not metrics["precision_gate_pending"]
