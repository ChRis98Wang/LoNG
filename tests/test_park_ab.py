"""Brake A/B must compare exactly one paired first episode per lane."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.evaluate import _park_ab_config, _park_initial_digest
from long_t1.odom_runtime import FMN_SCHEMA
from scripts import park_ab


def test_validate_fmn_phase_and_initial_state():
    phase = torch.tensor([[0, 0.5, 0.5, 0]]).repeat(2, 1)
    runtime = SimpleNamespace(
        replaces_step=True,
        defer_shadow=False,
        clock_tick=torch.zeros(2, 1),
        clock_origin=phase[:, :2].clone(),
        last_features=torch.rand(2, 12),
        hidden=torch.rand(2, 2, 5),
    )
    data = SimpleNamespace(
        root_link_pose_w=SimpleNamespace(torch=torch.rand(2, 7)),
        root_link_vel_w=SimpleNamespace(torch=torch.rand(2, 6)),
        joint_pos=SimpleNamespace(torch=torch.rand(2, 14)),
        joint_vel=SimpleNamespace(torch=torch.rand(2, 14)),
    )
    task = SimpleNamespace(
        _robot=SimpleNamespace(data=data),
        clock=SimpleNamespace(observe=lambda: SimpleNamespace(phase=phase)),
        dr=None,
        goals=torch.rand(2, 3),
        limit=torch.full((2,), 700),
    )
    digest = _park_initial_digest(task, runtime)
    assert digest == _park_initial_digest(task, runtime)
    data.joint_pos.torch[1, 1] += 0.01
    assert digest != _park_initial_digest(task, runtime)
    runtime.clock_origin[1, 1] += 0.1
    with pytest.raises(RuntimeError, match="primed"):
        _park_initial_digest(task, runtime)


def _arm(version, gain):
    return {
        "iteration": 68,
        "seed": 3029,
        "scene": "toy_empty_full",
        "initial_phase": [0, 0.5, 0.5, 0],
        "isaac": {"evaluation_dr": "clean"},
        "summary": {
            "park_ab": version,
            "odom_gain": gain,
            "park_initial_sha256": "same",
            "precision_smoke": False,
        },
        "episodes": [
            {
                "env": i,
                "goal_x_m": i + 0.65,
                "goal_y_m": 0.0,
                "goal_yaw_rad": 0.0,
                "budget_s": 14,
                "hold_required_ticks": 100,
                "park_phase": "brake",
                "park_entry_scale": 0.7 if version == "v3" else 1.0,
                "odo_episode_gain": gain,
                "pose_ticks": 100 if i == 0 else 20,
                "moving_in_pose_ticks": 0 if i == 0 else 10,
                "reached": True,
                "settled": version == "v4" and i == 0,
                "reason": "success" if version == "v4" and i == 0 else "timeout",
                "longest_hold_s": 2.0 if version == "v4" and i == 0 else 0.1,
                "odom_error_m": 0.1,
            }
            for i in range(2)
        ],
    }


def test_snapshot_survives_trainer_replace(tmp_path, monkeypatch, capsys):
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"pinned")
    calls = []

    def run(cmd, **kwargs):
        args = dict(zip(cmd[3::2], cmd[4::2], strict=True))
        assert kwargs["check"] and args["--dr-mode"] == "clean"
        assert args["--scene"] == "toy_empty_full" and args["--episodes"] == "2"
        assert Path(args["--checkpoint"]).read_bytes() == b"pinned"
        latest.write_bytes(b"next iteration")
        arm = (args["--park-ab"], int(args["--odom-gain"]))
        calls.append(arm)
        result = _arm(*arm)
        # Fixed evaluation scenes record the runtime gain in the summary only.
        for row in result["episodes"]:
            del row["odo_episode_gain"]
        if arm[0] == "v4":
            result["episodes"].reverse()
        Path(args["--output"]).write_text(json.dumps(result))

    monkeypatch.setattr(park_ab.subprocess, "run", run)
    park_ab.main(["--checkpoint", str(latest), "--episodes", "2", "--dr-mode", "clean"])
    output = capsys.readouterr().out
    assert calls == [("v3", 0), ("v4", 0), ("v3", 1), ("v4", 1)]
    assert "110/120 (91.7%)" in output and "新增站稳 1 局" in output
    assert "快照 SHA256\t" + hashlib.sha256(b"pinned").hexdigest() in output
    assert output.count("初始状态 SHA256 · clean\tsame") == 1
    assert "新控制+解析 · 到达 lane（从 0 计）\t[0, 1]" in output
    assert (
        list(tmp_path.iterdir()) == [latest]
        and latest.read_bytes() == b"next iteration"
    )


def test_report_identifies_targets_even_with_no_arrivals():
    arms = [_arm(v, g) for v, g, _ in park_ab.ARMS]
    for arm in arms:
        for row in arm["episodes"]:
            row["reached"] = False
    original = park_ab.report(arms, 2)
    assert original.count("到达 lane（从 0 计）\t[]") == 4
    assert "快照 SHA256\t未记录" in original
    for arm in arms:
        arm["episodes"].reverse()
    assert park_ab.report(arms, 2) == original
    for arm in arms:
        arm["episodes"][0]["goal_x_m"] = 1.50
    changed = park_ab.report(arms, 2)
    diffs = [
        a for a, b in zip(original.splitlines(), changed.splitlines(), strict=True) if a != b
    ]
    assert len(diffs) == 1 and diffs[0].startswith("目标 SHA256\t")


@pytest.mark.parametrize(
    "field",
    [
        "env",
        "goal_x_m",
        "park_initial_sha256",
        "odo_episode_gain",
        "park_entry_scale",
        "park_phase",
    ],
)
def test_reject_unpaired(field):
    arms = [_arm(v, g) for v, g, _ in park_ab.ARMS]
    if field == "park_initial_sha256":
        arms[-1]["summary"][field] = "mismatched"
    else:
        arms[-1]["episodes"][0][field] = 1 if field in ("env", "goal_x_m") else 0
    with pytest.raises(ValueError):
        park_ab.report(arms, 2)


def test_require_fitted_fmn_and_park():
    cfg = {
        "precision_stage": "park",
        "park_reward": "park-v3",
        "gru_odom": {"schema": FMN_SCHEMA},
    }
    data = {"config": cfg, "gru_odom": {"updates": 2}}
    _park_ab_config(data, "v4", "toy_empty_full", 1)
    assert cfg["park_control"] == "brake-v4" and cfg["park_reward"] == "park-v4"
    _park_ab_config(data, "v3", "toy_empty_full", 0)
    assert "park_control" not in cfg and cfg["park_reward"] == "park-v3"
    with pytest.raises(ValueError):
        _park_ab_config(data, "v3", "toy_empty_full", 0.25)
    data["gru_odom"]["updates"] = 0
    with pytest.raises(ValueError):
        _park_ab_config(data, "v3", "toy_empty_full", 1)
