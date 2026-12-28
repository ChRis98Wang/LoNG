"""Check paired distance populations from Park episode selection to clipboard."""

import json
import shutil
import subprocess

import pytest
import torch

from long_t1.isaac.park_course import ParkCourse
from scripts import monitor_long


def row(true=0.25, estimate=0.14, same_tick=0.35, odom=-0.08, bias=0.02, phase="brake"):
    return {
        "park_phase": phase,
        "goal_x_m": 1.0,
        "min_distance_m": true,
        "park_est_min_m": estimate,
        "park_est_at_closest_m": same_tick,
        "park_odom_along_at_closest_m": odom,
        "park_goal_bias_along_m": bias,
        "reached": False,
        "settled": False,
        "reason": "timeout",
        "pose_ticks": 0,
        "moving_in_pose_ticks": 0,
        "longest_hold_s": 0.0,
    }


def metrics(iteration, rows, phase="brake"):
    course = ParkCourse(torch.zeros(len(rows)), brake_drill=True)
    course.phase = phase
    m = {
        "precision_stage": "park",
        "iteration": iteration,
        "park_reward": "park-v5",
        "park_control": "brake-v5",
    }
    m["episodes"] = len(course.update(rows, m))
    return m


def log(tmp_path, *items):
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(m, allow_nan=False) + "\n" for m in items))
    return monitor_long.Log(path)


@pytest.mark.parametrize("phase", ["brake", "full"])
def test_common_valid_population_includes_misses_but_not_stale_or_drill(phase):
    old = row(phase=phase)
    del old["park_est_min_m"]
    invalid = dict(row(phase=phase), park_est_at_closest_m=float("nan"))
    rows = [row(phase=phase), old, invalid, row(phase="walk")]
    if phase == "brake":
        rows.append(dict(row(0.1, 0.1), goal_x_m=0.3))
    m = metrics(1, rows, phase)
    assert m["episodes"] == 3 and m["park_excluded_episodes"] == 1
    assert m["park_distance_episodes"] == 1
    assert m["park_true_25_rate"] == m["park_est_25_rate"] == m["park_est_14_rate"] == 1
    assert m["park_closest_error_m"] == pytest.approx(0.10)
    assert m["park_odom_along_m"] == -0.08
    assert m["park_goal_bias_along_mean_m"] == 0.02


def test_weighted_distance_coverage_and_incomplete_logs(tmp_path):
    old = dict(row(), park_goal_bias_along_m=None)
    first = metrics(1, [row(), old])
    second = metrics(2, [row(0.34, 0.15, 0.24, 0.1, -0.01)] * 3)
    missing = metrics(3, [old])
    partial = metrics(4, [row()])
    del partial["park_closest_mae_m"]
    report = log(tmp_path, first, second, missing, partial).report(
        100, {"park_closest_error_m", "park_true_25_rate"}
    )
    s = report["summary"]
    assert s["episodes"] == 7 and s["park_distance_episodes"] == 4
    assert s["park_true_25_rate"] == s["park_est_14_rate"] == 0.25
    assert s["park_est_25_rate"] == 1
    assert s["park_closest_error_m"] == pytest.approx(-0.05)
    assert s["park_closest_mae_m"] == pytest.approx(0.10)
    assert s["park_odom_along_m"] == pytest.approx(0.055)
    assert s["park_goal_bias_along_mean_m"] == pytest.approx(-0.0025)
    assert report["points"][-2:] == [{"iteration": 3}, {"iteration": 4}]
    assert (
        "park_distance_episodes"
        not in log(tmp_path, missing).report(100, set())["summary"]
    )


def test_no_cross_version_distance_summary(tmp_path):
    first = dict(metrics(1, [row()]), park_reward="park-v4", park_control="brake-v4")
    data = log(tmp_path, first, metrics(2, [row()]))
    current = data.report(100, set())["summary"]
    assert current["rows"] == 1 and current["park_reward"] == "park-v5"
    assert current["park_control"] == "brake-v5"
    mixed = data.report(100, set(), scope="all")["summary"]
    assert mixed["mixed"] and monitor_long.PARK_DISTANCE.isdisjoint(mixed)
    assert "park_distance_episodes" not in mixed


def test_card_and_copy_show_v5_distances_even_without_capture(tmp_path):
    if not (node := shutil.which("node")):
        pytest.skip("Node needed for embedded dashboard")
    data = log(tmp_path, metrics(1, [row(), row(0.35, 0.3, 0.33)]))
    summary = data.report(100, set())["summary"]
    source = (
        monitor_long.PAGE.read_text()
        .split("<script>")[1]
        .split('$("pause").onclick')[0]
    )
    js = """
    const r = {name:"Park", live:true, summary:DATA};
    console.log(JSON.stringify([card(r), summaryText([r]), tableText([r])]));
    """.replace("DATA", json.dumps(summary))
    card, text, table = json.loads(
        subprocess.check_output([node], input=source + js, text=True)
    )
    assert "常规距离配对 2 / 2 局" in card
    assert "真值进 25 cm 50.0%" in card and "估计进 14 cm 50.0%" in card
    for output in (card, text, table):
        assert "park-v5" in output and "brake-v5" in output
        assert "纵向里程偏差" in output and "纵向指令偏置" in output
    for output in (text, table):
        assert "常规 · 距离配对有效局数" in output
        assert "常规 · 估计进 25 cm 比例" in output
        assert "常规 · 真值最近点同拍距离绝对误差均值" in output
