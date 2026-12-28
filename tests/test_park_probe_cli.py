"""Validate paired Brake probes without launching Isaac Lab."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts import park_ab, park_probe


def _arm(dr, mode, *, n=2, version="v3", gain=0):
    sampled = mode == "sample"
    rows = []
    for lane in range(n):
        reached = sampled and lane == 0
        locked = sampled or lane == 0
        rows.append(
            {
                "env": lane,
                "goal_x_m": 0.65 + lane / n,
                "goal_y_m": 0,
                "goal_yaw_rad": 0,
                "budget_s": 14,
                "hold_required_ticks": 100,
                "position_tolerance_m": 0.14,
                "yaw_tolerance_rad": 0.1,
                "park_phase": "brake",
                "park_entry_scale": 0.7 if version == "v3" else 1.0,
                "pose_ticks": 100 if reached else 0,
                "reached": reached,
                "settled": reached,
                "reason": "success" if reached else "timeout",
                "longest_hold_s": 2.0 if reached else 0,
                "min_distance_m": 0.08 if reached else (0.25 if lane == 0 else 0.45),
                "distance_m": 0.11 if reached else 0.5,
                "estimated_min_m": 0.08 if locked else 0.35,
                "est_brake_ticks": 200,
                "true_brake_ticks": 100 if lane == 0 else 0,
                "lock_ticks": (100 if reached else 10) if locked else 0,
                "lock_outside_ticks": 10 if locked and not reached else 0,
                "first_lock_true_m": (0.10 if reached else 0.50) if locked else None,
                "last_2s_progress_m": None if reached else -0.02,
            }
        )
    return {
        "iteration": 1620,
        "seed": 3029,
        "scene": "toy_empty_full",
        "initial_phase": [0, 0.5, 0.5, 0],
        "isaac": {"evaluation_dr": dr},
        "summary": {
            "park_probe": mode,
            "park_ab": version,
            "odom_gain": gain,
            "park_initial_sha256": f"reset-{dr}",
            "precision_smoke": False,
        },
        "episodes": rows[::-1] if sampled else rows,
    }


def test_cli_pins_latest_and_reuses_first_goals(tmp_path, monkeypatch, capsys):
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"original")
    outputs = []
    calls = []
    snapshots = set()

    def run(command, *, check, stdout):
        assert check and stdout == sys.stderr
        assert command[:3] == [sys.executable, "-m", "long_t1.isaac.evaluate"]
        args = dict(zip(command[3::2], command[4::2], strict=True))
        assert "--park-ab" not in args and "--odom-gain" not in args
        assert args["--scene"] == "toy_empty_full"
        assert args["--seed"] == "3029" and args["--episodes"] == "64"
        assert args["--device"] == "cuda:3"
        assert args["--expected-iteration"] == "1620"
        snapshot = Path(args["--checkpoint"])
        assert snapshot != latest and snapshot.read_bytes() == b"original"
        snapshots.add(snapshot)
        latest.write_bytes(b"newer")
        if not outputs:
            assert "--park-goals" not in args
        else:
            assert Path(args["--park-goals"]) == outputs[0]
            assert outputs[0].is_file()
        pair = (args["--dr-mode"], args["--park-probe"])
        calls.append(pair)
        output = Path(args["--output"])
        assert output not in outputs
        outputs.append(output)
        output.write_text(json.dumps(_arm(*pair, n=64)))

    monkeypatch.setattr(park_probe.subprocess, "run", run)
    park_probe.main(["--checkpoint", str(latest), "--device", "cuda:3", "--expected-iteration", "1620"])
    assert calls == [
        ("clean", "mean"),
        ("clean", "sample"),
        ("checkpoint", "mean"),
        ("checkpoint", "sample"),
    ]
    assert len(snapshots) == 1
    assert all(not path.exists() for path in [*snapshots, *outputs])
    assert latest.read_bytes() == b"newer"
    output = capsys.readouterr().out
    assert "第 1620 轮 · seed 3029 · 每组 64 局" in output
    assert "快照 SHA256\t" + hashlib.sha256(b"original").hexdigest() in output
    assert "clean/mean · 到达 lane（从 0 计）\t[]" in output
    assert "clean/sample · 到达 lane（从 0 计）\t[0]" in output
    for dr in ("clean", "checkpoint"):
        assert output.count(f"初始状态 SHA256 · {dr}\treset-{dr}") == 1


def test_both_commands_emit_the_same_identity_for_common_clean_inputs():
    probes = [_arm(*pair) for pair in park_probe.ARMS]
    ab = [_arm("clean", "mean", version=v, gain=g) for v, g, _ in park_ab.ARMS]
    for arm in ab:
        for row in arm["episodes"]:
            row.update(moving_in_pose_ticks=0, odom_error_m=0.0)
    reports = [park_probe.report(probes, 2), park_ab.report(ab, 2)]
    for field in ("目标 SHA256", "初始状态 SHA256 · clean"):
        a, b = [next(r for r in txt.splitlines() if r.startswith(field)) for txt in reports]
        assert a == b


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_episodes_are_paired_by_lane_and_ticks_weighted_by_exposure(version):
    arms = [_arm(*pair, version=version, gain=1) for pair in park_probe.ARMS]
    arms[0]["episodes"][0]["closest"] = {"base_x_m": 0.4, "base_y_m": 0}
    text = park_probe.report(arms, 2)
    assert "clean/mean　未到达局最近点 1/2" in text
    assert "真值进25cm\t估计进25cm\t到达\t估计进14cm" in text
    assert f"控制 {version} · 里程计增益 1" in text
    assert "clean/mean\t1/2 (50.0%)\t2/2 (100.0%)\t1/2 (50.0%)" in text
    assert "clean/sample\t0.265\t0.080\t0.305\t-0.020/1\t1.000" in text
    assert "1/2 (50.0%)\t10/110 (9.1%)" in text
    assert (
        "clean/mean → clean/sample　新增到达 1 局，失去到达 0 局，净变化 +50.0" in text
    )
    assert "clean/sample → checkpoint/sample　新增到达 0 局，失去到达 0 局" in text


def test_absent_locks_and_incomplete_episodes_are_not_zero_measurements():
    arms = [_arm(*pair) for pair in park_probe.ARMS]
    for row in arms[0]["episodes"]:
        row.update(
            reason="failure",
            last_2s_progress_m=None,
            first_lock_true_m=None,
            lock_ticks=0,
            lock_outside_ticks=0,
        )
    assert "\t—\t0.000\t0/2 (0.0%)\t—\t0/2 (0.0%)\t—" in park_probe.report(arms, 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("env", 0),
        ("goal_x_m", 1.25),
        ("goal_yaw_rad", 0.02),
        ("odo_episode_gain", 1),
        ("park_phase", "walk"),
        ("park_entry_scale", 1.0),
        ("lock_outside_ticks", 11),
        ("position_tolerance_m", 0.22),
        ("yaw_tolerance_rad", 0.2),
        ("park_initial_sha256", "different"),
        ("park_probe", "mean"),
        ("iteration", 20),
        ("seed", 7),
        ("initial_phase", [0, 0, 0, 0]),
    ],
)
def test_reject_inconsistent_results(field, value):
    arms = [_arm(*pair) for pair in park_probe.ARMS]
    arm = arms[-1]
    if field in arm:
        arm[field] = value
    elif field in arm["summary"]:
        arm["summary"][field] = value
    else:
        arm["episodes"][0][field] = value
    with pytest.raises(ValueError):
        park_probe.report(arms, 2)
