"""Offline coverage of contact diagnostics, mixed runs and both clipboard formats."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_contact_stats_weight_only_logged_episodes_and_allow_overlaps(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rates = {
        "nonfoot_rate",
        "nonfoot_floor_rate",
        "nonfoot_base_rate",
        "nonfoot_hard_rate",
        "lane_exit_rate",
        "tilt_failure_rate",
        "low_base_rate",
        "toy_hit_rate",
    }
    base = {"stage": "toys", "level": 0, "mixed_course": 1}
    write(
        path,
        dict(base, iteration=1, episodes=500, all_episodes=700),
        dict(
            base,
            iteration=2,
            episodes=1,
            all_episodes=80,
            nonfoot_peak_n=130,
            **dict.fromkeys(rates, 1.0),
        ),
        dict(
            base,
            iteration=3,
            episodes=3,
            all_episodes=4,
            nonfoot_peak_n=20,
            **dict.fromkeys(rates, 0.0),
        ),
        dict(
            base, iteration=4, episodes=0, all_episodes=40, **dict.fromkeys(rates, 1.0)
        ),
    )
    log = board.Log(path)
    report = log.report(100, rates | {"nonfoot_peak_n"})
    s = report["summary"]
    assert s["episodes"] == 504 and s["nonfoot_peak_n"] == 130
    assert all(s[k] == 0.25 for k in rates)
    assert report["points"][0] == {"iteration": 1}
    assert report["points"][-1] == {"iteration": 4}
    assert not rates.intersection(log.report(1, rates)["summary"])


def test_mixed_evidence_without_marker_and_explicit_override(tmp_path):
    path = tmp_path / "metrics.jsonl"
    raw = {"iteration": 12, "stage": "toys", "level": 0}
    assert "mixed_course" not in board.course_fields(raw)
    assert board.course_fields({"mix_toy": 0.7, "active_toy": 0.69}) == {
        "stage": "toys",
        "mixed_course": 1,
    }
    groups = {"walk_episodes": 0, "stop_episodes": 2, "toy_episodes": 7}
    assert board.course_fields({**raw, **groups})["mixed_course"] == 1
    assert "mixed_course" not in board.course_fields(
        {**raw, **groups, "mixed_course": 0}
    )
    (tmp_path / "settings_0000011.json").write_text(
        json.dumps(
            {
                "train": {"iterations": 100},
                "toy": {
                    "scene": {"name": "curriculum"},
                    "curriculum": {"profile": "mixed14"},
                },
            }
        )
    )
    write(path, raw)
    assert board.latest_course(path)["mixed_course"] == 1
    assert board.Log(path).report(100, set())["summary"]["mixed_course"] == 1


def test_contact_card_and_clipboard_are_numeric_and_legacy_safe():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for browser formatting test")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = """
    const run = {name:'test',summary:{rows:1,stage:'toys',level:0,toy_count:4,
        active_toy:0.7, mix_toy:0.7, nonfoot_rate:0.75, nonfoot_base_rate:0,
        lane_exit_rate:0.125, toy_hit_rate:0.98, nonfoot_peak_n:64.5}};
    const old = {name:'old',summary:{rows:1,stage:'toys',level:0,toy_count:4}};
    console.log(JSON.stringify({
        card:card(run), text:summaryText([run]), table:tableText([run,old]),
        original:summaryText([old]), groups
    }));
    """
    result = json.loads(subprocess.check_output([node], input=source + js, text=True))
    for view in [result["text"], result["table"], result["card"]]:
        assert "可重叠" in view and "混合课程" in view
    assert "非足接触终止率　75.0%" in result["text"]
    assert "跑出赛道率　12.5%" in result["text"]
    assert "机身残差超限率　0.0%" in result["text"]
    assert "非足触地终止率　—" in result["text"]
    assert "非足接触终止率\t0.75\t" in result["table"]
    assert "非足触发峰值 · N\t64.5\t" in result["table"]
    assert "非足接触" not in result["original"]
    for group in result["groups"].values():
        assert set(group) <= board.COLUMNS | board.DERIVED
