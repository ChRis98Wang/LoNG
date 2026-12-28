"""Precision stages, last validation snapshots and copyable dashboard output."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def snapshot(iteration, precision_stage="place", **overrides):
    return {
        "iteration": iteration,
        "stage": "full",
        "precision_stage": precision_stage,
        "precision_gate_passed": 0,
        "precision_gate_windows": 1,
        "precision_gate_settle": 0.81,
        "precision_gate_hit": 0.32,
        "precision_gate_rear": 0.19,
        "precision_gate_coverage": 0.95,
        **overrides,
    }


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def phase_row(it, phase, **overrides):
    return snapshot(
        it,
        "park",
        curriculum_fixed=1,
        park_phase=phase,
        precision_short_goal=int(phase != "full"),
        park_stage_windows=1,
        park_stage_episodes=130,
        park_stage_required=2,
        park_stage_min=512,
        **overrides,
    )


def test_park_phase_segments_snapshots_and_denominators(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        phase_row(1, "walk", episodes=100, park_stage_forward=0.8),
        phase_row(
            2,
            "brake",
            episodes=1,
            park_pose_rate=0,
            park_hold_s=0,
            park_pose_ticks=3,
            park_moving_pose_fraction=1,
            park_stage_failure=0.5,
        ),
        phase_row(
            3,
            "brake",
            episodes=3,
            park_pose_rate=1,
            park_hold_s=1,
            park_pose_ticks=1,
            park_moving_pose_fraction=0,
            park_stage_failure=0.08,
            park_stage_forward=None,
        ),
    )
    log = board.Log(path)
    result = log.report(100, board.PARK_SNAPSHOTS)
    s = result["summary"]
    assert s["rows"] == 2 and s["excluded_rows"] == 1
    assert (
        s["park_pose_rate"]
        == s["park_hold_s"]
        == s["park_moving_pose_fraction"]
        == 0.75
    )
    assert s["park_pose_ticks"] == s["episodes"] == 4
    assert s["park_phase"] == board.latest_course(path)["park_phase"] == "brake"
    for row in (s, result["points"][-1], log.report(100, set(), "all")["summary"]):
        assert row["park_stage_failure"] == 0.08 and "park_stage_forward" not in row
    with path.open("a") as stream:
        stream.write(json.dumps(phase_row(4, "full", park_stage_settle=1.5)) + "\n")
    s = log.report(100, set())["summary"]
    assert s["rows"] == 1 and s["park_phase"] == "full"
    assert "park_stage_settle" not in s and "park_pose_rate" not in s
    assert "park_phase" not in board.course_fields(phase_row(5, "<script>"))


def test_park_counts_use_raw_rows_and_include_zeros(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        phase_row(1, "brake", episodes=0, park_pose_ticks=0),
        phase_row(
            2,
            "brake",
            episodes=3,
            park_pose_rate=2 / 3,
            park_hold_s=2.4 / 3,
            park_pose_ticks=250,
            park_moving_pose_fraction=248 / 250,
            settled=1 / 3,
        ),
        phase_row(
            3,
            "brake",
            episodes=20,
            park_pose_rate=0,
            park_hold_s=0,
            park_pose_ticks=0,
            settled=0,
        ),
    )
    log = board.Log(path)
    s = log.report(100, set())["summary"]
    assert s["park_pose_episodes"] == s["park_locked_ticks"] == 2
    assert s["park_pose_hold_s"] == pytest.approx(1.2)
    assert s["park_settled_episodes"] == 1 and s["episodes"] == 23
    s = log.report(1, set())["summary"]
    assert s["park_pose_episodes"] == s["park_settled_episodes"] == 0
    assert "park_locked_ticks" not in s and "park_pose_hold_s" not in s


def test_park_counts_reject_rounded_partial_and_cross_phase_data(tmp_path):
    path = tmp_path / "metrics.jsonl"
    # Combined fractions would reconstruct integers but neither row is exact.
    write(
        path,
        *(
            phase_row(
                i,
                "brake",
                episodes=3,
                park_pose_rate=p,
                settled=p,
                park_pose_ticks=3,
                park_moving_pose_fraction=p,
                park_hold_s=0.1,
            )
            for i, p in enumerate([0.333, 0.667], 1)
        ),
    )
    missing = {
        "park_pose_episodes",
        "park_locked_ticks",
        "park_pose_hold_s",
        "park_settled_episodes",
    }
    assert not missing.intersection(board.Log(path).report(100, set())["summary"])
    write(
        path,
        phase_row(
            1,
            "brake",
            episodes=1,
            settled=0,
            park_pose_rate=1,
            park_pose_ticks=10,
            park_moving_pose_fraction=1,
            park_hold_s=0.1,
        ),
        phase_row(2, "brake", episodes=2, park_pose_ticks=5),
        phase_row(
            3, "full", episodes=1, settled=1, park_pose_ticks=130, park_pose_rate=1
        ),
    )
    assert not missing.intersection(
        board.Log(path).report(100, set(), "all")["summary"]
    )
    write(
        path,
        phase_row(1, "brake", episodes=2, park_pose_ticks=1),
        phase_row(
            2,
            "brake",
            episodes=3,
            park_pose_ticks=1,
            park_pose_rate=1 / 3,
            settled=0,
            park_hold_s=0,
            park_moving_pose_fraction=1,
        ),
    )
    assert not missing.intersection(board.Log(path).report(100, set())["summary"])


def test_park_phase_gates_and_copy_output():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed to run the embedded formatting code")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    rows = [
        phase_row(
            1,
            "walk",
            park_stage_forward=0.75,
            park_stage_settle=0,
            park_forward_m=-0.12,
        ),
        phase_row(
            2,
            "brake",
            park_stage_settle=0.61,
            park_pose_rate=0.8,
            park_hold_s=1.1,
            park_moving_pose_fraction=0.2,
        ),
        phase_row(
            3,
            "full",
            episodes=5553,
            park_pose_rate=850 / 5553,
            park_pose_episodes=850,
            park_pose_hold_s=0.2327,
            park_locked_ticks=1,
            park_pose_ticks=50675,
            park_moving_pose_fraction=50674 / 50675,
            park_settled_episodes=1,
            settled=1 / 5553,
        ),
    ]
    js = """
    const elements = {};
    const document = {getElementById: id => elements[id] ??= {}};
    runs = DATA.map((s,i) => ({id:String(i),name:"test",live:true,age:1,summary:{rows:1,...s}}));
    index.runs = runs;
    tags();
    console.log(JSON.stringify({
      cards:runs.map(card), text:summaryText(runs), tsv:tableText(runs), guide:elements.courseGuide.textContent
    }));
    """.replace("DATA", json.dumps(rows))
    view = json.loads(subprocess.check_output([node], input=source + js, text=True))
    walk, brake, full = view["cards"]
    for rendered in (walk, view["text"], view["tsv"]):
        assert "空场直行训练" in rendered and "无需停车" in rendered
        assert "本窗已结 130 局（至少 512 局）" in rendered
        assert "约 1,000 轮" not in rendered
    for rendered in (brake, view["text"], view["tsv"]):
        assert "空场短距停车" in rendered and "站稳 ≥ 60%" in rendered
    for rendered in (walk, brake):
        assert "阶段验收" not in rendered and "未通过" not in rendered
    assert "稳定前进 75.0%" in walk and "站稳 61.0%" in brake
    assert "平均净前进 -0.12" in walk
    assert "真值位姿达标帧中未锁停 20.0%" in brake
    for rendered in (full, view["text"], view["tsv"]):
        assert (
            "真值位姿达标 850 局" in rendered
            and "达标局平均最长停稳 0.2327 s" in rendered
        )
        assert "已锁停帧 / 达标帧 1 / 50,675" in rendered
        assert "站稳局 / 结算局 1 / 5,553" in rendered
        assert "仍给运动指令" not in rendered
    assert "站稳局数\t\t\t1" in view["tsv"]
    for rendered in (full, view["text"]):
        assert "99.998%" in rendered and "0.0180%" in rendered
    assert "空场全程验收" in full and "阶段验收" in full
    assert "Geometry" in view["guide"] and "Predict" in view["guide"]
    assert "Park 最近窗稳定前进率\t0.75" in view["tsv"]


def test_gate_is_last_snapshot_in_summary_and_downsampled_bins(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [snapshot(i, episodes=i) for i in range(1, 363)]
    rows[-1] = snapshot(
        362,
        precision_gate_passed=1,
        precision_gate_windows=2,
        precision_gate_settle=0.91,
        precision_gate_hit=0.43,
        precision_gate_rear=0.26,
        precision_gate_coverage=1,
        precision_short_goal=False,
        precision_gate_required=2,
        precision_gate_window_size=512,
        precision_gate_pending=126,
        precision_gate_clean=0.56,
        precision_gate_evidence=0.75,
        precision_gate_odo_ratio=1.42,
        precision_gate_positive=19,
        precision_gate_negative=1105,
        precision_gate_selected=922,
        precision_gate_rear_steps=712,
        precision_gate_odo_n=4536,
    )
    write(path, *rows)
    report = board.Log(path).report(0, board.PRECISION_SNAPSHOTS)
    assert report["bin"] == 2 and report["summary"]["rows"] == 362
    for row in (report["summary"], report["points"][-1], board.latest_course(path)):
        assert all(row[key] == rows[-1][key] for key in board.PRECISION_SNAPSHOTS)
    assert report["summary"]["precision_stage"] == "place"
    assert report["summary"]["stage"] == "full"


def test_warmup_split_and_nullable_snapshot(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        snapshot(
            1000, "park", precision_short_goal=True, precision_gate_odo_ratio=1.35
        ),
        snapshot(
            1001,
            "park",
            precision_short_goal=False,
            precision_gate_odo_ratio=None,
            precision_gate_settle=None,
            precision_gate_pending=0,
        ),
    )
    log = board.Log(path)
    summary = log.report(100, set())["summary"]
    assert summary["rows"] == 1 and summary["excluded_rows"] == 1
    assert summary["precision_short_goal"] == summary["precision_gate_pending"] == 0
    summary = log.report(100, set(), "all")["summary"]
    assert (
        "precision_gate_odo_ratio" not in summary
        and "precision_gate_settle" not in summary
    )


def test_stage_split_settings_nulls_and_rewind(tmp_path):
    path = tmp_path / "metrics.jsonl"
    cfg = snapshot(0, "park", train={}, precision_gate_passed=1)
    (tmp_path / "settings_0000000.json").write_text(json.dumps(cfg))
    write(path, {"iteration": 1, "stage": "full", "precision_gate_hit": None})
    log = board.Log(path)
    for row in (log.report(100, set())["summary"], board.latest_course(path)):
        assert row["precision_stage"] == "park" and row["precision_gate_passed"] == 1
        assert "precision_gate_hit" not in row
    with path.open("a") as stream:
        stream.write('{"iteration":2,"stage":"full","precision_stage":"place"}\n')
    summary = log.report(100, set())["summary"]
    assert summary["rows"] == 1 and summary["precision_stage"] == "place"
    assert not board.PRECISION_SNAPSHOTS.intersection(summary)
    all_rows = log.report(100, set(), "all")["summary"]
    assert all_rows["mixed"] and all_rows["rows"] == 2
    assert not board.PRECISION_SNAPSHOTS.intersection(all_rows)
    with path.open("a") as stream:
        stream.write('{"iteration":2,"stage":"full","precision_gate_passed":0}\n')
    summary = log.report(100, set())["summary"]
    assert summary["rows"] == 2 and summary["precision_stage"] == "park"
    assert summary["precision_gate_passed"] == 0


def test_unknown_stage_and_invalid_rates_are_not_exposed(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(path, snapshot(1, "<script>"))
    for row in (
        board.Log(path).report(100, set())["summary"],
        board.latest_course(path),
    ):
        assert (
            "precision_stage" not in row
            and not board.PRECISION_SNAPSHOTS.intersection(row)
        )
    write(
        path,
        snapshot(
            2,
            "memory",
            precision_gate_passed=2,
            precision_gate_windows=-1,
            precision_gate_rear=None,
            precision_gate_coverage=1.1,
            precision_gate_hit=-0.1,
            precision_gate_settle=0,
            precision_gate_odo_ratio=-0.1,
            precision_gate_evidence=2.1,
            precision_gate_positive=2.5,
            precision_gate_negative=-1,
            precision_short_goal=2,
        ),
    )
    row = board.Log(path).report(100, set())["summary"]
    assert board.PRECISION_SNAPSHOTS.intersection(row) == {"precision_gate_settle"}
    assert row["precision_gate_settle"] == 0


def test_precision_cards_text_table_and_legacy_display():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed to run the embedded formatting code")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    rows = [
        snapshot(1, "park", curriculum_fixed=1, precision_gate_hit=None),
        snapshot(
            2,
            "place",
            curriculum_fixed=1,
            precision_gate_windows=2,
            precision_gate_passed=1,
        ),
        snapshot(3, "memory", stage="toys", mixed_course=1, level=0, toy_count=4),
        snapshot(
            4,
            "field",
            stage="toys",
            mixed_course=1,
            level=0,
            toy_count=4,
            precision_gate_pending=257,
            precision_gate_evidence=0.6,
            precision_gate_clean=0.31,
            precision_gate_positive=12,
            precision_gate_negative=190,
        ),
        snapshot(5, "park", curriculum_fixed=1, precision_short_goal=1),
        snapshot(
            6,
            "place",
            curriculum_fixed=1,
            precision_gate_odo_ratio=1.16,
            precision_gate_odo_n=4020,
            precision_gate_selected=519,
            precision_gate_rear_steps=170,
        ),
    ]
    js = """
    const elements = {};
    const document = {getElementById: id => elements[id] ??= {}};
    runs = DATA.map((s,i) => ({id:String(i),name:"test",live:true,age:1,summary:{rows:1,...s}}));
    index.runs = runs;
    tags();
    const old = {name:"old",summary:{rows:1,leg_trial:"precision",stage:"full"}};
    console.log(JSON.stringify({
      cards:runs.map(card), text:summaryText(runs), tsv:tableText([...runs, old]),
      tags:elements.choices.innerHTML, guide:elements.courseGuide.textContent, groups,
      old:[card(old), summaryText([old]), tableText([old])]
    }));
    """.replace("DATA", json.dumps(rows))
    view = json.loads(subprocess.check_output([node], input=source + js, text=True))
    park, place, memory, field, warm, waiting = view["cards"]
    assert "未通过" in park and "后脚证据 —" in memory
    assert "约 1,000 轮" in warm and "未通过" not in warm
    assert "空场短距预热" in warm and "空场全程" not in warm
    for rendered in (warm, view["text"], view["tsv"]):
        assert "短距回合不计入验收" in rendered
    for rendered in (field, view["text"], view["tsv"]):
        assert "本窗已结 257 局（至少 512 局）" in rendered
        assert "正样本需 ≥ 32" in rendered and "负样本需 ≥ 32" not in rendered
    assert (
        "正 / 负样本 12 / 190" in field
        and "零碰成功 31.0%" in field
        and "后脚证据 60.0%" in field
    )
    assert "2 s 平移误差比（GRU / 解析） 1.16" in waiting
    assert "留出片段需 ≥ 4,096" in waiting and "后脚运动落地需 ≥ 512" in waiting
    assert "已选落地需 ≥ 512" not in waiting and "2 s 误差比需 ≤ 0.80" in waiting
    assert "固定场景，不晋级" not in park
    assert "混合课程 · L0 · 4 个玩具" in field and "GRU 空间记忆" in memory
    for name in (
        "停车 (park)",
        "精准落足 (place)",
        "GRU 空间记忆 (memory)",
        "概率场 (field)",
    ):
        assert all(name in view[key] for key in ("tags", "text", "tsv"))
    for rendered in (place, view["text"], view["tsv"]):
        assert "已通过" in rendered and "连续达标 2 / 2 窗" in rendered
        assert "全部后脚运动落地" in rendered
    for rendered in (place, view["text"]):
        assert all(
            percent in rendered for percent in ("81.0%", "32.0%", "19.0%", "95.0%")
        )
    assert "最近验收窗已选落点 2 cm 命中率\t\t0.32\t0.32\t0.32\t" in view["tsv"]
    assert "最近验收窗整腿碰撞正样本数\t\t\t\t12\t" in view["tsv"]
    assert "停车 → 精准落足 → GRU 空间记忆 → 概率场" in view["guide"]
    assert all("Precision" not in value for value in view["old"])
    assert set(view["groups"]["Precision 验收"]) <= board.LAST


def test_signed_forward_distance_weighted_by_walk_episodes(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(
        path,
        phase_row(1, "walk", episodes=1, park_forward_m=0.1, park_abs_lateral_m=0.05),
        phase_row(2, "walk", episodes=3, park_forward_m=-0.3, park_abs_lateral_m=0.15),
    )
    s = board.Log(path).report(100, set())["summary"]
    assert s["park_forward_m"] == pytest.approx(-0.2)
    assert s["park_abs_lateral_m"] == pytest.approx(0.125)
