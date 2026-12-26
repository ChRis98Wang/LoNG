"""No dependency on Isaac Lab, network access or live training."""

import json
import shutil
import subprocess
from argparse import Namespace

import pytest

from scripts import monitor_long as board


def write(path, iteration, **fields):
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps({"iteration": iteration, **fields}), file=stream)


def test_adaptive_lr_does_not_hide_the_stage_window(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    for i in range(1, 6):
        write(
            path,
            i,
            stage="walk",
            level=12,
            toy_count=0,
            lr=i * 1e-6,
            next_lr=(i + 1) * 1e-6,
        )
    info = log.report(100, {"toy_count", "level"})
    assert info["summary"]["rows"] == 5
    assert "level" not in info["summary"] and info["summary"]["stage"] == "walk"
    assert all(row["toy_count"] == 0 and "level" not in row for row in info["points"])
    write(path, 6, stage="brake", level=13, toy_count=0, lr=6e-6, next_lr=7e-6)
    assert log.report(100, set())["summary"]["begin"] == 6
    write(path, 7, stage="full", level=14, toy_count=0)
    assert log.report(100, set())["summary"]["begin"] == 7
    write(path, 8, stage="toys", level=0, toy_count=4)
    write(path, 9, stage="toys", level=1, toy_count=6)
    s = log.report(100, set())["summary"]
    assert (
        s["stage"] == "toys"
        and s["level"] == 1
        and s["toy_count"] == 6
        and s["rows"] == 2
    )
    assert log.report(100, set(), "all")["summary"]["mixed"]
    write(path, 5, stage="walk", level=12, lr=5e-6, next_lr=6e-6)
    assert log.report(100, set())["summary"]["rows"] == 5
    assert len(log.iters) == len(log.stages) == 5


def test_index_agrees_with_summary_and_ignores_partial_tail(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(board, "gpu_status", dict)
    app = board.Dashboard(
        Namespace(
            root=[], run=[("0", "Control", tmp_path)], active_seconds=90, target_gib=20
        )
    )
    write(path, 1, level=3)
    assert "stage" not in app.index()["runs"][0]
    assert app.data({"id": ["0"]})["summary"]["level"] == 3
    write(path, 2, stage="brake", level=13, toy_count=13)
    with path.open("ab") as f:
        f.write(b'{"iteration":3')
    for data in (app.index()["runs"][0], app.data({"id": ["0"]})["summary"]):
        assert (
            data["stage"] == "brake" and data["toy_count"] == 0 and "level" not in data
        )
    assert board.course_fields({"stage": "<img src=x>"}) == {}


def test_card_and_copy_render_stage_and_respect_legacy(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for the inline dashboard formatting test")
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    runs = []
    for i, row in enumerate(
        (
            {"level": 4},
            {"level": 12, "stage": "walk", "toy_count": 0},
            {"level": 13, "stage": "brake", "toy_count": 0},
            {"level": 14, "stage": "full", "toy_count": 0},
            {"level": 0, "stage": "toys", "toy_count": 4},
        ),
        1,
    ):
        if row.get("stage") == "toys":
            row.update(
                selected_tracked=3,
                placement_moving_touchdowns=6,
                selected_coverage=0.5,
                selected_hit_rate_2cm=1,
                selected_error_mm=9,
                accepted_samples=12,
                pff_valid_fraction=0.25,
                pff_land_brier=0.1,
            )
        write(
            path,
            i,
            **row,
            episodes=5,
            reached=0,
            toy_events=0,
            hazard_positive_fraction=0,
        )
        runs.append({"name": "test", **log.report(100, set())})
    source = (
        board.PAGE.read_text(encoding="utf-8")
        .split("<script>")[1]
        .split('$("pause").onclick')[0]
    )
    js = """
    const data = DATA;
    console.log(JSON.stringify({cards:data.map(card), text:summaryText(data), tsv:tableText(data)}));
    """.replace("DATA", json.dumps(runs))
    result = json.loads(subprocess.check_output([node], text=True, input=source + js))
    assert "L4" in result["cards"][0]
    for field in ("选点覆盖率", "选点 2 cm 命中率", "PFF 落地 Brier"):
        assert field not in result["cards"][0] and field in result["cards"][-1]
        assert field in result["text"] and field in result["tsv"]
    for name, card in zip(
        ("空场行走", "短程刹停", "空场全程"), result["cards"][1:4], strict=True
    ):
        assert name + " · 0 个玩具" in card
        assert "风险标签没有正格" not in card
        assert name in result["text"] and name in result["tsv"]
    assert "L0 · 4 个玩具" in result["cards"][-1]
    assert "风险标签没有正格" in result["cards"][-1]
    assert "玩具数\t\t0\t0\t0\t4" in result["tsv"]
    assert "课程等级\t4\t\t\t\t0" in result["tsv"]


def test_placement_and_pff_use_their_own_denominators(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    for i, (n, moving, hit, error, valid, brier) in enumerate(
        [(1, 2, 1, 0, 0, 0.99), (9, 18, 0, 100, 0.5, 0.2), (0, 20, 0, 0, 1, 0.5)], 1
    ):
        write(
            path,
            i,
            selected_tracked=n,
            placement_moving_touchdowns=moving,
            selected_hit_rate_2cm=hit,
            selected_error_mm=error,
            selected_coverage=n / moving,
            accepted_samples=100,
            pff_valid_fraction=valid,
            pff_land_brier=brier,
        )
    report = log.report(100, set(board.WEIGHTED))
    data = report["summary"]
    assert data["selected_tracked"] == 10 and data["placement_moving_touchdowns"] == 40
    assert data["selected_hit_rate_2cm"] == pytest.approx(0.1)
    assert data["selected_error_mm"] == pytest.approx(90)
    assert data["selected_coverage"] == pytest.approx(0.25)
    assert data["pff_valid_fraction"] == pytest.approx(0.5)
    assert data["pff_land_brier"] == pytest.approx(0.4)
    assert "pff_land_brier" not in report["points"][0]
    assert "selected_hit_rate_2cm" not in report["points"][2]


def test_pff_lite_window_weighting_and_metadata(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    write(path, 1, method="pff15", experiment_id="T1-20261226-02", pff_land_brier=0.1,
          pff_valid_fraction=1, accepted_samples=60)
    old = log.report(100, set())["summary"]
    assert old["method"] == "pff15" and old["pff_land_brier"] == pytest.approx(0.1)
    info = {"method": "pff-lite", "experiment_id": "T1-20261226-03"}
    for i, (n, frac, swing, roll) in enumerate(((20, 0, 0.9, 0.9), (50, 0.2, 0.1, 0.4), (30, 1, 0.5, 0)), 2):
        write(path, i, **info, accepted_samples=n, pff_valid_fraction=frac,
              pff_swing_brier=swing, pff_roll_brier=roll)
    result = log.report(100, set(board.PFF_BRIER))
    s = result["summary"]
    assert board.latest_course(path) == info
    assert {k: s[k] for k in info} == info
    assert s["begin"] == 2 and "pff_land_brier" not in s
    assert not set(board.PFF_BRIER).intersection(result["points"][0])
    assert s["pff_valid_fraction"] == pytest.approx(0.4)
    assert s["pff_swing_brier"] == pytest.approx(0.4)
    assert s["pff_roll_brier"] == pytest.approx(0.1)
    assert board.identity_fields({"method": "<img>", "experiment_id": "=1+1"}) == {}
    node = shutil.which("node")
    if node:
        source = board.PAGE.read_text(encoding="utf-8").split("<script>")[1].split('$("pause").onclick')[0]
        js = """
        const run = {name:"t1",summary:DATA};
        console.log(JSON.stringify([card(run), summaryText([run]), tableText([run])]));
        """.replace("DATA", json.dumps(s))
        for text in json.loads(subprocess.check_output([node], text=True, input=source + js)):
            assert "pff-lite" in text and "T1-20261226-03" in text
            assert "PFF 摆动含落地 Brier" in text and "PFF 后轮滚动 Brier" in text
            assert "PFF 落地 Brier" not in text
