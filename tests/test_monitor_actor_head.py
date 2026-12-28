"""Actor ablations and K warning statistics remain distinct from leg locks."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def actor(variant="target", width=12):
    return {
        "actor_control": "foot-head-v1",
        "actor_variant": variant,
        "actor_condition_width": width,
    }


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_actor_config_fallback_variant_and_width_segments(tmp_path):
    path = tmp_path / "metrics.jsonl"
    (tmp_path / "settings_0000000.json").write_text(
        json.dumps({"train": {}, **actor()})
    )
    write(path, {"iteration": 1})
    log = board.Log(path)
    for row in (board.latest_course(path), log.report(100, set())["summary"]):
        assert actor().items() <= row.items()
    with path.open("a") as stream:
        stream.write('{"iteration":2,"actor_variant":"lead"}\n')
    summary = log.report(100, set())["summary"]
    assert summary["rows"] == 1 and summary["actor_variant"] == "lead"
    assert "actor_condition_width" not in summary
    with path.open("a") as stream:
        for i, width in enumerate([18, 20], start=3):
            stream.write(json.dumps({"iteration": i, **actor("lead", width)}) + "\n")
    assert log.report(100, set())["summary"]["rows"] == 1
    report = log.report(100, {"actor_condition_width"}, "all")
    assert (
        report["summary"]["mixed"]
        and actor("lead", 20).items() <= report["summary"].items()
    )
    assert [p.get("actor_condition_width") for p in report["points"]] == [
        12,
        None,
        18,
        20,
    ]
    with path.open("a") as stream:
        stream.write('{"iteration":2}\n')
    assert log.report(100, set())["summary"]["rows"] == 2


def test_actor_allowlist_and_legacy(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for values in ({}, actor("<script>"), {**actor(), "actor_control": "unknown"}):
        write(path, {"iteration": 1, **values})
        for row in (
            board.latest_course(path),
            board.Log(path).report(100, set())["summary"],
        ):
            assert not board.ACTOR_FIELDS.intersection(row)
    for width in (None, -3, True, 1.5):
        write(path, {"iteration": 1, **actor(width=width)})
        assert (
            "actor_condition_width" not in board.Log(path).report(100, set())["summary"]
        )


def test_lead_bins_weight_by_eligible_pairs(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [{"iteration": i, **actor("full")} for i in range(1, 363)]
    rows[0].update(
        k_lead_valid=0, k_lead_positive=0, k_lead_predicted=0.8, k_lead_brier=0.6
    )
    rows[-3].update(k_lead_valid=6, k_lead_positive=1)
    rows[-2].update(
        k_lead_valid=1,
        k_lead_positive=1,
        k_lead_predicted=0.8,
        k_lead_brier=0.04,
        leg_supervised=300,
    )
    rows[-1].update(
        k_lead_valid=3,
        k_lead_positive=0,
        k_lead_predicted=0.1,
        k_lead_brier=0.01,
        leg_supervised=1,
    )
    write(path, *rows)
    keys = {
        "k_lead_valid",
        "k_lead_positive",
        "k_lead_positive_rate",
        "k_lead_predicted",
        "k_lead_brier",
    }
    report = board.Log(path).report(0, keys)
    assert report["bin"] == 2
    assert report["points"][0] == {
        "iteration": 2,
        "k_lead_valid": 0,
        "k_lead_positive": 0,
    }
    for row, valid in ((report["points"][-1], 4), (report["summary"], 10)):
        assert row["k_lead_valid"] == valid
        assert row["k_lead_positive"] == (1 if valid == 4 else 2)
        assert row["k_lead_positive_rate"] == pytest.approx(
            row["k_lead_positive"] / valid
        )
        assert row["k_lead_brier"] == pytest.approx(0.0175)
        assert row["k_lead_predicted"] == pytest.approx(0.275)


def test_actor_charts_cards_and_copy():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed to run the embedded formatting code")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = """
    const heads = VARIANTS.map(actor_variant => ({name:"run",summary:{rows:1,actor_variant,
      actor_control:"foot-head-v1", actor_condition_width:24}}));
    const run = heads.at(-1);
    Object.assign(run.summary,{k_lead_valid:40,k_lead_positive:3,k_lead_positive_rate:0.075,
      k_lead_predicted:0.2,k_lead_brier:0.031});
    const old = {name:"old",summary:{rows:1,leg_trial:"precision"}};
    console.log(JSON.stringify({
      cards:heads.map(card), legends:heads.map(mark), text:summaryText([run]),
      tsv:tableText([run, old]), groups, old:[card(old),summaryText([old]),tableText([old])]
    }));
    """.replace("VARIANTS", json.dumps(board.ACTOR_VARIANTS))
    view = json.loads(subprocess.check_output([node], input=source + js, text=True))
    for variant, card, legend in zip(
        board.ACTOR_VARIANTS, view["cards"], view["legends"]
    ):
        assert variant in card and variant in legend
    for output in (view["cards"][-1], view["text"], view["tsv"]):
        assert "Actor 额外输入维数" in output and "foot-head-v1" in output
        assert (
            "玩具场每腿非地面冲击" in output
            and "80–120 ms" in output
            and "60 N" in output
        )
    for output in (view["cards"][-1], view["text"]):
        assert "7.5%" in output and "20.0%" in output and "0.03100" in output
    assert (
        "Actor Head 实验\tfull\t" in view["tsv"]
        and "K 实测正例率\t0.075\t" in view["tsv"]
    )
    assert "K 预警" not in view["cards"][0]
    for output in view["old"]:
        assert "Actor Head" not in output and "K 预警" not in output
    for group in ("Actor Head", "K 预警"):
        assert set(view["groups"][group]) <= board.COLUMNS
