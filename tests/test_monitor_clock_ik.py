"""IK supervision is transient even though the gait clock remains enabled."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long

MEANS = {"clock_ik_loss", "clock_ik_valid_fraction"}
FIELDS = {"clock_ik_weight", "clock_ik_end", "clock_ik_off"} | MEANS
ACTIVE = {
    "clock_ik_weight": 0.4,
    "clock_ik_end": 4,
    "clock_ik_off": 0,
    "clock_ik_loss": 0.5,
    "clock_ik_valid_fraction": 1,
}
OFF = {"clock_ik_weight": 0, "clock_ik_end": 4, "clock_ik_off": 1}


def report(directory, *rows, scope="current"):
    path = directory / "metrics.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                dict(iteration=i, clock_gait="trot-v1", clock_gait_width=16, **row)
            )
            + "\n"
            for i, row in enumerate(rows, 1)
        )
    )
    return monitor_long.Log(path).report(100, FIELDS, scope)


def test_weight_is_last_and_only_active_rows_contribute_to_means(tmp_path):
    last = dict(
        ACTIVE, clock_ik_weight=0.0002, clock_ik_loss=0, clock_ik_valid_fraction=0.25
    )
    s = report(tmp_path, {}, ACTIVE, last)["summary"]
    assert (s["rows"], s["excluded_rows"]) == (2, 1)
    assert s["clock_ik_weight"] == 0.0002 and s["clock_ik_end"] == 4
    assert s["clock_ik_loss"] == 0.25 and s["clock_ik_valid_fraction"] == 0.625

    for scope in ("current", "all"):
        data = report(tmp_path, {}, ACTIVE, last, OFF, scope=scope)
        s = data["summary"]
        assert s["rows"] == (1 if scope == "current" else 4)
        assert OFF.items() <= s.items()
        assert MEANS.isdisjoint(s) and MEANS.isdisjoint(data["points"][-1])
    assert FIELDS.isdisjoint(report(tmp_path, ACTIVE, {}, scope="all")["summary"])


def test_clock_ik_card_and_clipboard(tmp_path):
    if not (node := shutil.which("node")):
        pytest.skip("Node needed for embedded dashboard")
    summaries = [report(tmp_path, row)["summary"] for row in ({}, ACTIVE, OFF)]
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
    """.replace("DATA", json.dumps(summaries))
    old, active, off = json.loads(
        subprocess.check_output([node], input=source + js, text=True)
    )
    for output in old:
        assert "时钟 IK" not in output
    for output in active[:2]:
        assert "启用中" in output and "0.4000" in output and "100.0%" in output
        assert "时钟 IK 原始损失均值" in output and "时钟 IK 归零轮次" in output
    for output in off[:2]:
        assert "已关闭" in output and "时钟 IK 末轮权重" in output
    for output in off:
        assert "时钟 IK 原始损失均值" not in output and "有效监督腿比例" not in output
    assert "时钟 IK 监督（1 为关闭）\t0" in active[2]
    assert "时钟 IK 监督（1 为关闭）\t1" in off[2]
    assert "时钟 IK 末轮权重\t0\n" in off[2]
