"""Warm-up validation uses latest snapshots, independent of the PPO dashboard."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def gate(kind, **kw):
    row = {
        "updates": 178,
        "iterations": 26,
        "positive": 42,
        "negative": 3000,
        "pending": 26,
        "windows": 1,
        "passed": 0,
        "brier": 0.008,
        "loss": 0.113,
    }
    if kind == "geometry":
        row.update(
            known=0.48,
            rear_known=0.22,
            gap_mae_mm=16.2,
            safe_recall=0.75,
            unsafe_recall=0.35,
        )
    else:
        row.update(rate=0.014, predicted=0.016, lift=1.27, skill=0.41)
    row.update(kw)
    return {f"warmup_{kind}_{key}": value for key, value in row.items()}


def test_snapshot_is_current_and_prevents_ppo_fallback(tmp_path):
    log = tmp_path / "metrics.jsonl"
    cfg = {
        "warmup_stage": "geometry",
        "warmup_limit": 500,
        "warmup_status": "passed",
        "warmup_passed": True,
        "warmup_geometry_passed": True,
        "actor_control": "foot-head-v1",
        "actor_variant": "target",
        "leg_trial": "geometry",
        "precision_stage": "memory",
        "precision_gate_passed": 1,
        "train": {"num_envs": 544, "minibatches": 4, "epochs": 3, "iterations": 500},
        "ppo": {"target_kl": 0.03},
        "toy": {"scene": {"name": "toy_l0_4"}},
    }
    (tmp_path / "settings_0000000.json").write_text(json.dumps(cfg))
    rows = [
        dict(iteration=i, samples=5000, warmup_status="training", **gate("geometry"))
        for i in range(1, 363)
    ]
    rows[-1] = {
        "iteration": 362,
        "warmup_holdout_envs": 68,
        "optimizer_steps": 1,
        "target_kl": 0.03,
        "warmup_lead_positive": 2,
        "warmup_geometry_positive": 0,
        "warmup_geometry_brier": None,
        "collect_s": 1,
        "update_s": 0.25,
        "samples": 5000,
    }
    write(log, *rows)
    report = board.Log(log).report(0, board.WARMUP_SNAPSHOTS)
    assert report["bin"] == 2
    for row in (report["summary"], board.latest_course(log)):
        assert row["warmup_stage"] == "geometry"
        assert row["warmup_limit"] == 500
        assert row["level"] == 0 and row["toy_count"] == 4
        assert all(
            k not in row
            for k in (
                "precision_stage",
                "leg_trial",
                "warmup_status",
                "precision_gate_passed",
                "optimizer_steps",
                "optimizer_steps_planned",
                "target_kl",
                "actor_variant",
                "epochs",
                "minibatches",
            )
        )
    for row in (report["summary"], board.latest_course(log), report["points"][-1]):
        assert row["warmup_geometry_positive"] == 0
        assert row["warmup_holdout_envs"] == 68
        for key in (
            "warmup_passed",
            "warmup_geometry_brier",
            "warmup_geometry_passed",
            "warmup_lead_positive",
        ):
            assert key not in row
    assert report["summary"]["samples_per_s"] == 4000


def test_stage_transition_rewind_and_validation(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        dict(iteration=1, warmup_stage="geometry", **gate("geometry")),
        {
            "iteration": 2,
            "warmup_stage": "predict",
            "warmup_status": "<script>",
            "warmup_event_skill": -0.33,
            "warmup_event_predicted": 1.1,
            "warmup_lead_windows": -1,
            "warmup_lead_passed": 2,
            "warmup_lead_positive": 1.5,
        },
    )
    log = board.Log(path)
    row = log.report(100, set())["summary"]
    assert row["rows"] == 1 and row["warmup_stage"] == "predict"
    assert "warmup_status" not in row
    assert set(row) & board.WARMUP_SNAPSHOTS == {"warmup_event_skill"}
    assert row["warmup_event_skill"] == -0.33
    assert "warmup_geometry_known" not in log.report(0, set(), "all")["summary"]
    with path.open("a") as stream:
        stream.write(
            '{"iteration":2,"warmup_stage":"<script>","precision_stage":"field"}\n'
        )
    row = log.report(100, set())["summary"]
    assert "warmup_stage" not in row and row["precision_stage"] == "field"
    assert not set(row) & board.WARMUP_SNAPSHOTS


def test_cards_charts_and_clipboard():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed to execute dashboard rendering")
    common = dict(
        iteration=181,
        stage="toys",
        level=0,
        toy_count=4,
        num_envs=544,
        warmup_holdout_envs=68,
        warmup_stage="predict",
        precision_stage="field",
        warmup_limit=1000,
        warmup_status="training",
        warmup_passed=0,
        **gate("event", passed=1, windows=2, pending=0),
        **gate("lead", skill=-0.03),
    )
    rows = [
        dict(
            common,
            warmup_stage="geometry",
            warmup_status="smoke",
            precision_stage="memory",
            **gate("geometry", gap_mae_mm=19, unsafe_recall=0.25),
        ),
        common,
        dict(common, warmup_status="exhausted"),
        dict(common, warmup_status="passed", warmup_passed=1),
        dict(
            common,
            warmup_status="passed",
            warmup_passed=1,
            **gate("lead", passed=1, windows=2, pending=0),
        ),
    ]
    code = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = """
    const elements = {};
    const document = {getElementById: id => elements[id] ??= {}};
    runs = DATA.map((s,i) => ({id:String(i),name:"test",live:true,age:1,summary:{rows:1,...s}}));
    index.runs = runs;
    tags();
    const old = {name:"old",summary:{rows:1,precision_stage:"field"}};
    console.log(JSON.stringify({
      cards:runs.map(card), text:summaryText(runs), tsv:tableText(runs),
      tags:elements.choices.innerHTML, guide:elements.courseGuide.textContent, groups,
      old:[card(old), summaryText([old]), tableText([old])]
    }));
    """.replace("DATA", json.dumps(rows))
    view = json.loads(subprocess.check_output([node], input=code + js, text=True))
    geom, active, exhausted, partial, passed = view["cards"]
    assert (
        "短测，不晋级" in geom
        and "间隙 MAE 19 mm" in geom
        and "危险点召回率 ≥ 30.0%" in geom
    )
    assert "预热中" in active and "技能分需 > 0" in active
    assert "到达上限，停止晋级" in exhausted
    assert "验收记录不完整" in partial
    assert "已通过，可启动 Field" in passed
    for data in (*view["cards"], view["text"], view["tsv"]):
        assert "KL" not in data and "PPO" not in data and "阶段验收" not in data
    for data in (active, view["text"], view["tsv"]):
        assert "Actor 冻结" in data and "留出" in data
        assert "碰撞概率场 · 已通过" in data and "K 预警 · 未通过" in data
        assert "连续达标 1 / 2 窗" in data and "连续达标 2 / 2 窗" in data
    assert "几何预测预热" in view["tags"] and "碰撞概率场与 K 预警预热" in view["tags"]
    assert "K 预警预热" in view["guide"]
    for name in ("几何预热", "概率场预热", "K 预警预热"):
        assert set(view["groups"][name]) <= board.WARMUP_SNAPSHOTS
    assert all("留出环境数" not in x and "预热验收" not in x for x in view["old"])


def test_new_field_ramp_and_course_guide(tmp_path):
    path = tmp_path / "metrics.jsonl"
    (tmp_path / "settings_0000000.json").write_text(
        json.dumps(
            {"warmup_schema": "heldout-l0-v1", "precision_stage": "field", "train": {}}
        )
    )
    write(path, {"iteration": 1, "field_gain": 0}, {"iteration": 2, "field_gain": 0.15})
    row = board.Log(path).report(100, set())["summary"]
    assert row["rows"] == 2 and row["field_gain"] == 0.15
    assert row["warmup_schema"] == "heldout-l0-v1" and "warmup_stage" not in row
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed to execute dashboard rendering")
    code = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = (
        "const s = "
        + json.dumps(row)
        + "; console.log(coursePath(s), card({name:'new',summary:s}));"
    )
    view = subprocess.check_output([node], input=code + js, text=True)
    assert "几何预测预热" in view and "Field 排序与附加输入增益 15.0%" in view
    assert "独立监督预热" not in view
