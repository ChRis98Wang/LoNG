"""Copyable CLI reporting on staged and mixed-course episode streams."""

import json

import pytest

from scripts.audit_toy import contact_report, stage_rows, window


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_mixed_audit_checks_all_rows_then_selects_toy_lanes(tmp_path):
    metrics = [
        {
            "iteration": 10,
            "mixed_course": 1,
            "samples": 64,
            "all_episodes": 3,
            "episodes": 2,
            "toy_episodes": 2,
        },
        {
            "iteration": 11,
            "mixed_course": 1,
            "samples": 64,
            "all_episodes": 1,
            "episodes": 0,
            "toy_episodes": 0,
        },
    ]
    rows = [
        {"iteration": 10, "scene": "toy_empty_brake"},
        {"iteration": 10, "scene": "toy_l0_4"},
        {"iteration": 10, "stage": "toys"},
        {"iteration": 11, "stage": "full"},
        {"iteration": 12, "stage": "toys"},  # metrics not yet written
    ]
    write(tmp_path / "metrics.jsonl", metrics)
    path = tmp_path / "episodes.jsonl"
    write(path, rows)
    assert window(tmp_path, 128) == (metrics[::-1], rows[1:3][::-1])
    assert stage_rows(tmp_path, "toys", 2) == rows[1:3]
    assert stage_rows(tmp_path, "brake") == [rows[0]]
    write(path, rows[1:])
    with pytest.raises(ValueError, match="episode counts"):
        window(tmp_path, 128)
    write(path, [*rows[:3], {"iteration": 11, "stage": "toys"}])
    with pytest.raises(ValueError, match="toy episode counts"):
        window(tmp_path, 128)


def test_unmixed_audit_includes_stopping_rows_and_accepts_legacy_logs(tmp_path, capsys):
    write(tmp_path / "metrics.jsonl", [{"iteration": 10, "samples": 64, "episodes": 1}])
    rows = [{"iteration": 10, "stage": "full", "failure_causes": ["nonfoot_contact"]}]
    write(tmp_path / "episodes.jsonl", rows)
    assert window(tmp_path, 64)[1] == rows
    contact_report(rows)
    text = capsys.readouterr().out
    assert "缺少逐刚体" in text
    assert "触发力中位" not in text


def test_force_rules_overlap_and_pose_coverage(capsys):
    trigger = {
        "rule": "floor",
        "link": "FL_KNEE",
        "object": "floor",
        "time_s": 3.7,
        "force_n": 10.1,
        "peak_n": 15.2,
        "threshold_n": 5.0,
        "substep": 8,
    }
    residual = dict(
        trigger, rule="base_residual", link="BASELINK", object="nonfloor_residual"
    )
    hard = dict(
        trigger,
        rule="hard_residual",
        object="toy",
        force_n=68.9,
        threshold_n=60,
        peak_n=148.6,
        time_s=3.69,
        substep=4,
        peak_time_s=3.695,
        partner_path="/World/envs/env_0/Obstacle_0_1/geometry/mesh",
    )
    start = {
        "time_s": 3.6,
        "base_x_m": 0.7,
        "base_y_m": 0.5,
        "vy_m_s": 0.8,
        "height_m": 0.38,
        "tilt_deg": 5,
        "roll_deg": -1.0,
        "pitch_deg": 4.8,
    }
    end = dict(start, time_s=3.7, base_y_m=0.58, tilt_deg=15, height_m=0.28)
    row = {
        "reason": "failure",
        "scene": "toy_l0_4",
        "layout_variant": 2,
        "duration_s": 3.7,
        "failure_causes": ["nonfoot_contact", "lane_exit"],
        "first_toy_contact": dict(residual, time_s=2.5),
        "nonfoot_triggers": [trigger, residual, dict(trigger, link="FR_KNEE"), hard],
        "failure_pose_trace": [start, dict(start, time_s=3.68), end],
        "audit_peak_x_m": 1.1,
    }
    other = dict(
        row,
        failure_causes=["lane_exit"],
        first_toy_contact=None,
        nonfoot_triggers=[],
        failure_pose_trace=[dict(end, base_y_m=-0.57)],
    )
    contact_report([row, other, {"failure_causes": ["nonfoot_contact"]}])
    text = capsys.readouterr().out
    assert "同时触发 1" in text and "不含非足接触的越界 1" in text
    assert "toy_l0_4 #2  2 / 1 / 2" in text
    assert "终止前 20 ms → 终止  1 局  倾角中位 ° 5.0 → 15.0" in text
    assert "越界前未记录玩具接触 1/2 局" in text
    assert "时间记录覆盖 2/3" in text and "首次接触至失败均值 s 1.2（1 局）" in text
    assert "非足触发明细覆盖 1/2" in text
    assert "'floor': 1" in text and "'base_residual': 1" in text
    assert "floor / FL_KNEE / floor  1  10.10 / 15.20  5  3.7000" in text
    assert "base_residual / BASELINK / nonfloor_residual" in text
    assert "首次触发 3.6900 s  物理子步 4" in text
    assert "峰值 148.60 N  峰值时间 3.6950 s" in text
    assert hard["partner_path"] in text
    assert "3.600 / -1.0 / 4.8 / 0.380" in text
    assert "越界方向 +Y / -Y  1 / 1" in text
    assert "最早快照至终止平均间隔 s 0.1" in text
    assert "倾角 °  5 → 15" in text and "离地高度 m  0.38 → 0.28" in text


def test_probe_reads_one_checkpoint_and_restores_environment(
    monkeypatch, tmp_path, capsys
):
    import os
    import sys

    from long_t1.isaac import evaluate
    from scripts import audit_toy

    def fake(checkpoint, **kwargs):
        assert checkpoint == tmp_path / "latest.pt"
        assert kwargs["episodes"] == 16 and kwargs["scene"] == "toy_l0_4"
        assert kwargs["dr_mode"] == "checkpoint" and kwargs["device"] == "cpu"
        assert "output" not in kwargs and os.getenv("LONG_CONTACT_PAIRS") == "1"
        kwargs["episode_report"]([])
        return {"toy_count": 4}

    monkeypatch.setattr(evaluate, "evaluate", fake)
    monkeypatch.setenv("LONG_CONTACT_PAIRS", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_toy", "--probe", "16", "--device", "cpu", str(tmp_path / "latest.pt")],
    )
    audit_toy.main()
    assert os.environ["LONG_CONTACT_PAIRS"] == "0" and not list(tmp_path.iterdir())
    assert '"toy_count": 4' in capsys.readouterr().out
