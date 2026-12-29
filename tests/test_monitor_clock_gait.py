"""Keep the gait clock distinct from the landing head in monitor and clipboard."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long

CLOCK = {"clock_gait": "trot-v1", "clock_gait_width": 16}
GRADS = {"actor_phase_grad", "actor_gait_grad"}


def report(directory, *rows):
    path = directory / "metrics.jsonl"
    actor = {
        "actor_control": "foot-head-v1",
        "actor_variant": "target",
        "actor_condition_width": 20,
    }
    path.write_text(
        "".join(
            json.dumps(dict(actor, iteration=i, **row)) + "\n"
            for i, row in enumerate(rows, 1)
        )
    )
    return monitor_long.Log(path).report(100, GRADS)


def test_gait_change_starts_segment_and_missing_gradients_stay_missing(tmp_path):
    data = report(
        tmp_path,
        {},
        dict(CLOCK, actor_phase_grad=0.0),
        dict(CLOCK, actor_phase_grad=0.5, actor_gait_grad=0.125),
    )
    s = data["summary"]
    assert s["rows"] == 2 and s["excluded_rows"] == 1
    assert s["clock_gait"] == "trot-v1" and s["clock_gait_width"] == 16
    assert s["actor_condition_width"] == 20
    assert s["actor_phase_grad"] == 0.25 and s["actor_gait_grad"] == 0.125
    assert data["points"][0] == {"iteration": 2, "actor_phase_grad": 0.0}


def test_settings_fallback_requires_known_clock(tmp_path):
    (tmp_path / "settings_0.json").write_text(json.dumps(dict(CLOCK, train={})))
    assert report(tmp_path, {})["summary"]["clock_gait_width"] == 16
    for bad in (
        {"clock_gait": None},
        {"clock_gait_width": 20},
        {"clock_gait_width": "16"},
    ):
        assert CLOCK.keys().isdisjoint(report(tmp_path, bad)["summary"])


def test_clock_card_and_clipboard_omit_unrecorded_metrics(tmp_path):
    if not (node := shutil.which("node")):
        pytest.skip("Node needed for embedded dashboard")
    old = report(tmp_path, {})["summary"]
    new = report(tmp_path, dict(CLOCK, actor_phase_grad=0.25, actor_gait_grad=0.0))[
        "summary"
    ]
    assert GRADS.isdisjoint(old) and CLOCK.keys().isdisjoint(old)
    source = (
        monitor_long.PAGE.read_text()
        .split("<script>")[1]
        .split('$("pause").onclick')[0]
    )
    js = """
    console.log(JSON.stringify(DATA.map(summary => {
      const r = {name:"Park", live:true, summary};
      return [card(r), summaryText([r]), tableText([r])];
    })));
    """.replace("DATA", json.dumps([old, new]))
    legacy, current = json.loads(
        subprocess.check_output([node], input=source + js, text=True)
    )
    for output in legacy:
        assert "时钟步态" not in output and "原相位输入" not in output
    for output in current:
        assert "trot-v1" in output and "时钟步态输入维数" in output
        assert "原相位输入（8 维）权重梯度范数" in output
        assert "时钟步态输入（16 维）权重梯度范数" in output
    assert (
        "Actor 额外输入维数\t20" in current[2] and "时钟步态输入维数\t16" in current[2]
    )
    assert "权重梯度范数\t0.25" in current[2] and "权重梯度范数\t0\n" in current[2]
