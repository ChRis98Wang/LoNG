"""Leg-trial telemetry uses observed lock counts, independently of PPO samples."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_leg_counts_and_observed_sample_weights(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        {
            "iteration": 1,
            "leg_trial": "field",
            "leg_supervised": 1,
            "leg_positive": 1,
            "leg_predicted": 0.8,
            "leg_event_brier": 0.04,
            "episodes": 100,
        },
        {
            "iteration": 2,
            "leg_trial": "field",
            "leg_supervised": 3,
            "leg_positive": 0,
            "leg_predicted": 0.1,
            "leg_event_brier": 0.01,
            "episodes": 1,
        },
        {
            "iteration": 3,
            "leg_trial": "field",
            "leg_supervised": 6,
            "leg_positive": 1,
            "leg_positive_rate": 1 / 6,
        },
        {
            "iteration": 4,
            "leg_trial": "field",
            "leg_supervised": 0,
            "leg_positive": 0,
            "leg_predicted": 0.9,
            "leg_event_brier": 0.88,
            "leg_positive_rate": 0.7,
        },
    )
    log = board.Log(path)
    keys = {
        "leg_supervised",
        "leg_positive",
        "leg_event_brier",
        "leg_predicted",
        "leg_positive_rate",
    }
    report = log.report(100, keys)
    result = report["summary"]
    assert result["leg_trial"] == "field"
    assert result["leg_supervised"] == 10 and result["leg_positive"] == 2
    assert result["leg_positive_rate"] == pytest.approx(0.2)
    assert result["leg_predicted"] == pytest.approx(0.275)
    assert result["leg_event_brier"] == pytest.approx(0.0175)
    assert report["points"][-1] == {
        "iteration": 4,
        "leg_supervised": 0,
        "leg_positive": 0,
    }
    assert not (keys - {"leg_supervised", "leg_positive"}).intersection(
        log.report(1, keys)["summary"]
    )


def test_trial_fallback_segmentation_and_legacy_logs(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(path, {"iteration": 1}, {"iteration": 2, "leg_trial": "geometry"})
    (tmp_path / "settings_0000000.json").write_text(
        json.dumps({"train": {}, "leg_trial": "precision"})
    )
    log = board.Log(path)
    s = log.report(100, set())["summary"]
    assert s["leg_trial"] == "geometry" and s["rows"] == 1
    with path.open("a") as stream:
        stream.write('{"iteration": 2}\n')
    s = log.report(100, set())["summary"]
    assert s["leg_trial"] == "precision" and s["rows"] == 2
    write(path, {"iteration": 1, "leg_trial": "<tag>"})
    assert "leg_trial" not in board.Log(path).report(100, set())["summary"]


def test_leg_card_and_clipboard_only_for_new_logs():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for browser formatting test")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = """
    const run = {name:"test", summary:{rows:1,leg_trial:"field",leg_supervised:40,
      leg_positive:3,leg_positive_rate:0.075,leg_predicted:0.2,leg_event_brier:0.031}};
    const old = {name:"old", summary:{rows:1}};
    console.log(JSON.stringify([card(run), summaryText([run]), tableText([run, old]),
      summaryText([old]), summaryText([{name:"p",summary:{rows:1,leg_trial:"precision"}}])]));
    """
    card, text, tsv, old, precision = json.loads(
        subprocess.check_output([node], input=source + js, text=True)
    )
    for view in (card, text, tsv):
        assert "整腿实验" in view and "field" in view and "整腿监督样本数" in view
    for view in (card, text):
        assert "7.5%" in view and "20.0%" in view and "0.03100" in view
    assert "整腿实验\tfield\t" in tsv and "整腿实测碰撞率\t0.075\t" in tsv
    assert "整腿" not in old
    assert "整腿实验　precision" in precision and "整腿碰撞 Brier　—" in precision
