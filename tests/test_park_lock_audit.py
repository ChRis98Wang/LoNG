"""Park telemetry uses the pre-action sensor gate and post-action dwell predicate."""

import json
import shutil
import subprocess
import sys

import pytest
import torch
from test_monitor_precision20 import write
from test_toy_audit import Trace

from long_t1.isaac.park_course import ParkCourse
from long_t1.isaac.precision_control import parking_control
from long_t1.isaac.task import goal_features
from scripts import audit_toy, monitor_long


def goal(distance, yaw):
    return goal_features(torch.tensor([[distance, 0.0]]), torch.tensor([yaw]))


def test_frame_partitions_reset_and_distinct_breaks():
    t = Trace()
    t.precision_stage, t.park_control = "park", "brake-v4"
    for i, (d, yaw, speed, turn) in enumerate(
        (
            (0.12, 0.09, 0, 0),
            (0.15, 0, 0.15, -0.30),
            (0.10, -0.11, 0, 0.30),
            (0.20, 0.15, 0.15, 0),
            (0.12, 0, 0, 0),
        )
    ):
        t.actor_goal = goal(d, yaw)
        locked, _ = parking_control(t.actor_goal, ~t.moving, 0.14, 0.10, t.park_control)
        t.moving = ~locked
        if i == 4:
            t.moving.fill_(True)  # A real inconsistency must be detectable.
        t.speed.fill_(speed)
        t.angular[:, 2] = turn
        t.tick()
    t.pos[:, 0] = (
        2.8  # Outside the pose gate, breaks a streak but counts in neither partition.
    )
    t.tick()
    (row,) = t.rows()
    assert row["pose_ticks"] == 5 and row["hold_breaks"] == 2
    assert row["park_pose_counts"] == {
        "locked_ticks": 1,
        "lock_distance_ticks": 1,
        "lock_yaw_ticks": 1,
        "lock_both_ticks": 1,
        "lock_anomaly_ticks": 1,
        "speed_ticks": 1,
        "yaw_rate_ticks": 1,
        "speed_both_ticks": 1,
        "stopped_ticks": 2,
    }
    assert row["hold_break_causes"] == {
        "position": 1,
        "heading": 0,
        "speed": 1,
        "yaw_rate": 1,
        "failure": 0,
    }
    assert row["first_capture"]["actor_pre_distance_ok"]
    assert row["first_capture"]["actor_pre_yaw_ok"]
    t.audit.reset(t.ids)
    t.pos.copy_(t.goals)
    t.tick()
    assert t.rows()[0]["park_pose_counts"]["speed_both_ticks"] == 0


def test_v3_old_gate_and_v4_inclusive_boundary():
    t = Trace()
    t.precision_stage = "park"
    t.actor_goal = goal(0.12, 0.09)
    t.tick()
    (row,) = t.rows()
    assert row["park_pose_counts"]["lock_both_ticks"] == 1
    assert row["park_entry_scale"] == 0.70
    t.audit.reset(t.ids)
    t.park_control = "brake-v4"
    t.actor_goal = goal(0.14, 0.0)
    t.moving.zero_()
    t.tick()
    (row,) = t.rows()
    assert row["first_capture"]["actor_pre_distance_ok"]
    assert row["park_entry_scale"] == 1


def brake_log(tmp_path):
    course = ParkCourse(torch.zeros(3), brake_drill=True)
    course.phase = "brake"
    t = Trace(3)
    t.precision_stage, t.park_control = "park", "brake-v4"
    t.actor_goal = torch.cat([goal(0.22, 0.09), goal(0.12, 0.09), goal(0.18, 0.15)])
    t.moving[1] = False
    t.tick()
    t.speed[1] = 0.15
    t.angular[1, 2] = 0.30
    t.tick()
    records = [
        dict(
            r,
            reason="timeout",
            reached=True,
            settled=False,
            iteration=1,
            goal_x_m=x,
            park_phase=phase,
        )
        for r, x, phase in zip(t.rows(), [1.0, 0.3, 1.8], ["brake", "brake", "walk"])
    ]
    metrics = {
        "precision_stage": "park",
        "park_reward": "park-v4",
        "iteration": 1,
        "episodes": 1,
        "samples": 131072,
    }
    assert course.update(records, metrics) == records[:1]
    assert metrics["park_stage_episodes"] == metrics["park_excluded_episodes"] == 1
    write(tmp_path / "metrics.jsonl", metrics)
    write(tmp_path / "episodes.jsonl", *records)
    return metrics


def test_separate_drill_and_regular_cli_and_monitor(tmp_path, monkeypatch, capsys):
    m = brake_log(tmp_path)
    assert m["park_lock_distance_ticks"] == 2 and m["park_locked_ticks"] == 0
    assert m["park_drill_locked_ticks"] == 2 and m["park_drill_pose_ticks"] == 2
    assert (
        m["park_drill_break_speed"]
        == m["park_drill_break_yaw_rate"]
        == m["park_drill_hold_breaks"]
        == 1
    )
    monkeypatch.setattr(sys, "argv", ["audit_toy", str(tmp_path), "--park-window", "1"])
    audit_toy.main()
    text = capsys.readouterr().out
    assert "Park brake  1 局" in text and "Park drill（不计验收）  1 局" in text
    assert "全部达标帧 · 动作前未锁停  仅距离 2" in text and "连续停稳中断 1 次" in text
    path = tmp_path / "metrics.jsonl"
    write(path, m, dict(m, iteration=2))
    settings = {
        "train": {"num_envs": 512},
        "distributed": {
            "world_size": 4,
            "num_envs_per_rank": 512,
            "global_num_envs": 2048,
        },
    }
    (tmp_path / "settings_0000000.json").write_text(json.dumps(settings))
    s = monitor_long.Log(path).report(100, set())["summary"]
    assert (
        s["park_reward"] == "park-v4"
        and s["num_envs"] == s["world_size"] * s["num_envs_per_rank"] == 2048
    )
    assert s["park_lock_distance_ticks"] == s["park_drill_locked_ticks"] == 4
    assert s["park_drill_hold_breaks"] == 2 and s["park_hold_breaks"] == 0
    write(path, dict(m, park_reward="park-v3"), dict(m, iteration=2))
    log = monitor_long.Log(path)
    assert log.report(100, set())["summary"]["rows"] == 1
    assert (
        "park_lock_distance_ticks" not in log.report(100, set(), scope="all")["summary"]
    )


def test_card_and_clipboard_include_both_populations(tmp_path):
    if not (node := shutil.which("node")):
        pytest.skip("Node needed for embedded dashboard")
    m = brake_log(tmp_path)
    write(
        tmp_path / "metrics.jsonl",
        dict(m, park_control="brake-v4", park_fmn_windows=2, park_fmn_switch=1),
    )
    s = monitor_long.Log(tmp_path / "metrics.jsonl").report(100, set())["summary"]
    source = (
        monitor_long.PAGE.read_text()
        .split("<script>")[1]
        .split('$("pause").onclick')[0]
    )
    js = """
    const r = {name:"test", live:true, summary:DATA};
    console.log(JSON.stringify([card(r), summaryText([r]), tableText([r])]));
    """.replace("DATA", json.dumps(s))
    card, text, table = json.loads(
        subprocess.check_output([node], input=source + js, text=True)
    )
    assert "常规 · 达标帧 2，已锁停 0" in card and "近距练习 · 停稳中断 1 次" in card
    assert "FMN 接管达标 2 / 2 窗" in card and "停车控制器 · brake-v4" in card
    for output in (text, table):
        assert "常规 · 未锁停帧 · 动作前仅距离超限" in output
        assert "近距练习 · 中断涉及偏航角速度超限次数" in output
        assert "本统计段 FMN 接管切换次数" in output and "brake-v4" in output


def test_optional_fmn_counts_and_switch_event(tmp_path):
    path = tmp_path / "metrics.jsonl"
    base = {
        "precision_stage": "park",
        "park_phase": "brake",
        "park_control": "brake-v4",
    }
    write(path, dict(base, iteration=1))
    s = monitor_long.Log(path).report(100, set())["summary"]
    assert "park_fmn_windows" not in s and "park_fmn_switch" not in s
    write(
        path,
        dict(base, iteration=1, park_fmn_windows=1, park_fmn_switch=0, odo_gain=0),
        dict(
            base,
            iteration=2,
            park_fmn_windows=2,
            park_fmn_switch=1,
            odo_gain=1,
            odo_gru_yaw_100_rad=0.01,
            odo_n_100=300,
        ),
        dict(
            base,
            iteration=3,
            park_fmn_windows=2,
            park_fmn_switch=0,
            odo_gain=1,
            odo_gru_yaw_100_rad=0.03,
            odo_n_100=100,
        ),
    )
    log = monitor_long.Log(path)
    s = log.report(100, set())["summary"]
    assert s["rows"] == 2 and s["odo_gru_yaw_100_rad"] == pytest.approx(0.015)
    assert s["park_fmn_windows"] == 2 and s["park_fmn_switch"] == 1
    assert log.report(1, set())["summary"]["park_fmn_switch"] == 0
