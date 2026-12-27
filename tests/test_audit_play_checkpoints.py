from pathlib import Path

import pytest
import torch

from scripts.audit_play_checkpoints import HEADERS, main, summary


def checkpoint(level=13, scene="curriculum"):
    return {
        "iteration": 11820,
        "config": {
            "toy": {"scene": {"name": scene}},
            "placement": {"method": "clearance"},
            "foothold_control": "spatial",
            "ppo": {"risk_field": 0, "placement_weight": 0.5},
        },
        "curriculum": {
            "level": level,
            "stage_window_episodes": 512,
            "min_window_episodes": 2048,
            "_window_total": 56,
            "_window_reached": 42,
            "_window_light_touch": 28,
            "_promote_streak": 1,
            "consecutive_promote": 2,
            "brake_settle_rate": 0.85,
            "full_settle_rate": 0.85,
            "walk_reach_rate": 0.75,
            "walk_max_failure_rate": 0.10,
        },
    }


@pytest.mark.parametrize(
    ("code", "label"), [(12, "空场行走"), (13, "空场停车"), (14, "空场全程")]
)
def test_empty_stage_and_gru(code, label):
    data = checkpoint(code)
    data["config"]["gru_odom"] = {"gain": 0.0}
    data["gru_odom"] = {"updates": 150}
    row = summary(data)
    assert row[:8] == (
        11820,
        "clearance/spatial",
        "课程",
        label,
        0,
        "关",
        "56/512",
        "1/2",
    )
    assert ("0.75" if code == 12 else "0.85") in row[8]
    assert row[9] == "150/0.0"
    assert "75.0%" in row[-1] and "50.0%" in row[-1]
    assert ("失败" in row[-1]) == (code == 12)


def test_toy_thresholds_fixed_scene_and_unknown():
    data = checkpoint(0)
    row = summary(data)
    assert row[3:8] == ("玩具 L0", 4, "开", "56/2048", "1/2")
    assert "0.75" in row[8] and "0.5" in row[8]
    data["curriculum"]["progressive_dr"] = False
    assert "0.65" in summary(data)[8]
    data = checkpoint(14, "toy_l11_96")
    assert summary(data)[2:9] == ("固定", "玩具 L11", 96, "开", "—", "—", "—")
    data["config"]["ppo"]["placement_weight"] = 0
    assert summary(data)[5] == "关"
    for level in [-1, None, False, 15]:
        assert summary(checkpoint(level))[3:6] == ("未知", "未知", "未知")


def test_scan_and_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = checkpoint(1)
    cfg = data["config"]
    del cfg["placement"], cfg["foothold_control"]
    cfg["ppo"]["risk_field"] = 0.25
    path = Path("risk/latest.pt")
    path.parent.mkdir()
    torch.save(data, path)
    assert main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split("\t") == list(HEADERS)
    assert lines[2].startswith("risk/latest.pt\t11820\trisk/free")
    cfg["pff"] = {}
    cfg["ppo"]["risk_field"] = 0
    torch.save(data, "pff.pt")
    torch.save({}, "invalid.pt")
    assert main([".", str(path)]) == 1
    output = capsys.readouterr()
    assert "invalid.pt" in output.err and output.out.count("risk/latest.pt") == 1
    assert "pff15/free" in output.out
