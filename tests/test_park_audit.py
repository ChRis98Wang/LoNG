"""Park diagnostics are offline and must keep sensor and simulator times distinct."""

import json
import sys

import pytest

from scripts import audit_toy as audit


def row(d, yaw, v, omega, *, moving=True, phase="brake", it=2):
    snap = {
        "distance_m": 0.08,
        "heading_rad": 0.01,
        "speed_m_s": v,
        "yaw_rate_rad_s": omega,
        "actor_pre_distance_m": d,
        "actor_pre_yaw_rad": yaw,
        "moving": moving,
        "remaining_s": 3.4,
    }
    return {
        "iteration": it,
        "park_phase": phase,
        "scene": "toy_empty_full",
        "reason": "timeout",
        "reached": True,
        "settled": False,
        "goal_x_m": 1.35,
        "min_distance_m": 0.08,
        "position_tolerance_m": 0.14,
        "yaw_tolerance_rad": 0.1,
        "pose_ticks": 10,
        "moving_in_pose_ticks": 10 if moving else 0,
        "longest_hold_s": 0.08,
        "hold_required_ticks": 100,
        "hold_break_causes": {"speed": 1},
        "first_capture": snap,
        "closest": dict(snap),
    }


def test_two_snapshots_exclusive_buckets_and_actual_hold(capsys):
    rows = [
        row(0.12, 0, 0.15, 0),
        row(0.08, -0.08, 0, -0.3),
        row(0.11, -0.08, 0.2, 0.4),
        row(0.08, 0.03, 0.01, 0.1),
        row(0.12, 0.08, 0, 0, moving=False),
    ]
    rows[0]["closest"]["heading_rad"] = 0.11
    rows[1]["first_capture"]["remaining_s"] = 1.97
    audit.park_report(rows)
    output = capsys.readouterr().out
    assert "已锁停 10/50" in output
    assert "平均最长连续停稳 0.080 s" in output
    assert "首次位姿达标  快照 5/5  已锁停 1  剩余时间不足 1" in output
    assert "仅距离 1  仅航向 1  两项均超 1  两项均在内圈 1" in output
    assert "仅线速度超限 1  仅偏航角速度超限 1  两项均超 1  两项均合格 2" in output
    assert "最近点且位姿达标  快照 4/5" in output


def test_phase_transition_exact_end_and_incomplete_last_line(
    tmp_path, monkeypatch, capsys
):
    def write(name, data):
        (tmp_path / name).write_text(
            "".join(json.dumps(r) + "\n" for r in data) + '{"partial":'
        )

    def metrics(i, phase, excluded=0):
        return {
            "iteration": i,
            "park_phase": phase,
            "park_reward": "park-v3",
            "episodes": 1,
            "park_excluded_episodes": excluded,
            "samples": 32,
        }

    write(
        "metrics.jsonl",
        [metrics(1, "walk"), metrics(2, "brake", 1), metrics(3, "full")],
    )
    stale = row(0, 0, 0, 0, phase="walk")
    walk = dict(stale, iteration=1)
    brake = row(0.12, 0, 0, 0)
    full = row(0.12, 0, 0, 0, phase="full", it=3)
    write("episodes.jsonl", [walk, stale, brake, full])
    monkeypatch.setattr(
        sys, "argv", ["audit_toy", str(tmp_path), "--park-window", "2", "--end", "2"]
    )
    audit.main()
    out = capsys.readouterr().out
    assert "轮次 1–2  排除跨阶段旧回合 1" in out
    assert "Park brake  1 局" in out and "Park full" not in out
    assert audit.window(tmp_path, 32, end=2)[1] == [brake]
    with pytest.raises(ValueError, match="requested 4"):
        audit.window(tmp_path, None, iterations=4)
    write("episodes.jsonl", [walk, brake, full])
    with pytest.raises(ValueError, match="Park phase"):
        audit.window(tmp_path, None, end=2, iterations=2)


def test_unknown_snapshots_and_empty_denominators(capsys):
    r = row(0.15, 0, 0, 0)
    r["first_capture"].pop("actor_pre_yaw_rad")
    r["closest"] = None
    audit.park_report([r])
    assert capsys.readouterr().out.count("无可用快照") == 2
    r.update(pose_ticks=0, moving_in_pose_ticks=0, reached=False)
    audit.park_report([r])
    output = capsys.readouterr().out
    assert "位姿达标 0" in output and "平均累计" not in output


def test_drill_is_not_a_regular_brake_or_a_stale_lane(tmp_path):
    ordinary = row(0.12, 0, 0, 0)
    drill = dict(ordinary, park_drill=True, goal_x_m=0.30)
    stale = dict(ordinary, park_phase="walk")
    metrics = {
        "iteration": 2,
        "samples": 256,
        "park_phase": "brake",
        "episodes": 1,
        "park_excluded_episodes": 1,
        "park_drill_episodes": 1,
    }
    (tmp_path / "metrics.jsonl").write_text(json.dumps(metrics) + "\n")
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text("".join(json.dumps(r) + "\n" for r in (drill, stale, ordinary)))
    assert audit.window(tmp_path, 256)[1] == [ordinary]
    assert audit.stage_rows(tmp_path, "brake") == [ordinary]
    episodes.write_text("".join(json.dumps(r) + "\n" for r in (stale, stale, ordinary)))
    with pytest.raises(ValueError, match="Park phase"):
        audit.window(tmp_path, 256)


def test_separate_analytic_and_fmn_at_the_switch(capsys):
    unlocked = row(.19, 0, .2, 0)
    locked = row(.09, 0, .05, 0, moving=False)
    audit.park_report([dict(unlocked, odo_episode_gain=0.), dict(locked, odo_episode_gain=1.)])
    output = capsys.readouterr().out
    assert "已锁停 0/10" in output and "已锁停 10/10" in output
    assert "已锁停 10/20" not in output


def test_approach_describes_misses_when_no_lane_reached(capsys):
    misses = []
    for left, lateral in ((.2, 0), (.3, .1), (.5, 0)):
        # Goal bearing (0.6, 0.8) deliberately differs from world X.
        r = row(.45, 0., .1, 0.)
        d = (left**2 + lateral**2)**.5
        r.update(goal_x_m=.6, goal_y_m=.8, reached=False, pose_ticks=0,
                 moving_in_pose_ticks=0, min_distance_m=d, distance_m=d+.03)
        r["closest"].update(base_x_m=.6-.6*left-.8*lateral, base_y_m=.8-.8*left+.6*lateral)
        misses.append(r)
    audit.park_report(misses)
    output = capsys.readouterr().out
    assert "≤40 cm 2/3" in output and "≤25 cm 1/3" in output and "到达 0/3" in output
    assert "结束比最近远 +0.030 m" in output
    assert "沿目标方向剩余中位数 +0.300 m" in output
    assert "绝对侧偏中位数 0.000 m" in output
