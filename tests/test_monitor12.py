"""Offline coverage for both GRU training modes and the course monitor."""

import json
from argparse import Namespace

import pytest

from scripts import monitor_long as board


def append(path, iteration, **fields):
    with path.open("a") as stream:
        print(json.dumps({"iteration": iteration, **fields}), file=stream)


def dashboard(root, runs=()):
    return board.Dashboard(
        Namespace(root=[root], run=runs, active_seconds=90, target_gib=20)
    )


def test_discover_and_bind_standalone_odom(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "gpu_status", dict)
    stand = tmp_path / "shadow"
    stand.mkdir()
    path = stand / "odometry.jsonl"
    manifest = {
        "actor_iteration": 11820,
        "arguments": {
            "scene": "toy_empty_full",
            "iterations": 500,
            "num_envs": 256,
            "steps": 128,
            "lr": None,
            "device": "cuda:6",
        },
    }
    (stand / "odometry_settings.json").write_text(json.dumps(manifest))
    append(path, 1, odo_gain=0, odo_updates=1, seconds=2.0, odo_loss=0.28)
    app = dashboard(tmp_path)
    (row,) = app.index()["runs"]
    assert row["odo_only"] == row["curriculum_fixed"] == 1 and row["stage"] == "full"
    assert row["toy_count"] == 0 and "level" not in row
    s = app.data({"id": [row["id"]]})["summary"]
    assert s["target"] == 500 and s["actor_iteration"] == 11820
    assert s["num_envs"] == 256 and s["steps"] == 128 and s["samples"] == 32768
    assert (
        s["samples_per_s"] == 16384 and "cycle_s" not in s and "collect_share" not in s
    )
    assert s["odo_loss"] == 0.28 and s["odo_gain"] == 0 and s["odo_updates"] == 1
    append(path, 2, scene="toy_l0_4", seconds=4, actor_iteration=12345)
    explicit = dashboard(tmp_path, [("6", "Odo", stand)])
    (row,) = explicit.index()["runs"]
    assert row["name"] == "Odo" and row["gpu"] == "6"
    s = explicit.data({"id": [row["id"]]})["summary"]
    assert s["actor_iteration"] == 12345 and s["begin"] == 2
    for data in (row, s):
        assert data["stage"] == "toys" and data["level"] == 0 and data["toy_count"] == 4
        assert data["odo_only"] == data["curriculum_fixed"] == 1


def test_without_manifest_and_same_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "gpu_status", dict)
    append(tmp_path / "metrics.jsonl", 1, stage="walk", episodes=5)
    append(
        tmp_path / "odometry.jsonl", 1, scene="toy_l1_6", odo_gain=1, odo_updates=140
    )
    (tmp_path / "odometry_settings.json").write_text("{")
    app = dashboard(tmp_path, [("0", "Test", tmp_path)])
    rows = app.index()["runs"]
    assert len(rows) == 2
    summaries = {r["stage"]: app.data({"id": [r["id"]]})["summary"] for r in rows}
    assert "odo_only" not in summaries["walk"]
    s = summaries["toys"]
    assert s["odo_only"] == s["curriculum_fixed"] == 1 and s["toy_count"] == 6
    assert s["target"] is None and s["odo_updates"] == 140
    assert "optimizer_steps_planned" not in s


@pytest.mark.parametrize("horizon", (25, 50, 100, 200, 300, 400))
def test_valid_odom_windows_and_last_snapshot(tmp_path, horizon):
    path = tmp_path / "metrics.jsonl"
    key = f"odo_n_{horizon}"
    base = f"odo_base_xy_{horizon}_m"
    corrected = f"odo_gru_xy_{horizon}_m"
    yaw = f"odo_gru_yaw_{horizon}_rad"
    for i, n, value in [(1, 3, 0.02), (2, 1, 0.10), (3, 0, 1.00)]:
        append(
            path,
            i,
            stage="full",
            episodes=i,
            odo_updates=i,
            odo_gain=0.1,
            **{key: n, base: 2 * value, corrected: value, yaw: value / 2},
        )
    append(
        path,
        4,
        stage="full",
        odo_buffer_steps=64,
        curriculum_stage_limit=0,
        curriculum_stage_episodes=500,
        curriculum_forced_total=2,
        spatial_ttl_s=8,
    )
    log = board.Log(path)
    info = log.report(100, {base, corrected, yaw, "odo_updates"})
    s = info["summary"]
    assert s[key] == 4 and s[base] == pytest.approx(0.08)
    assert s[corrected] == pytest.approx(0.04) and s[yaw] == pytest.approx(0.02)
    assert corrected not in info["points"][-2] and corrected not in info["points"][-1]
    assert s["odo_updates"] == 3 and s["odo_gain"] == pytest.approx(0.1)
    assert s["curriculum_stage_limit"] == 0 and s["curriculum_stage_episodes"] == 500
    assert s["curriculum_forced_total"] == 2 and s["spatial_ttl_s"] == 8
    append(path, 5, stage="toys", level=0, odo_buffer_steps=64)
    assert "odo_updates" not in log.report(100, set())["summary"]


def test_bootstrap_indices_need_toy_evidence():
    for level, stage in enumerate(("walk", "brake", "full"), 12):
        assert board.course_fields({"level": level}) == {}
        assert board.course_fields({"level": level, "toy_count": 4}) == {}
        for fields in ({"toy_count": 0}, {"toy_events": 0}, {"toy_peak_n": 0}):
            assert board.course_fields({"level": level, **fields}) == {
                "stage": stage,
                "toy_count": 0,
            }
