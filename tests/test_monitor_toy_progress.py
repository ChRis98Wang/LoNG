"""Toy curriculum snapshots, landing denominators and clipboard rendering."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def append(path, iteration, **fields):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(dict(iteration=iteration, **fields)), file=f)


def settings(directory, start, scene="curriculum"):
    cfg = {
        "train": {"iterations": 500},
        "toy": {"curriculum": {"staged": True}, "scene": {"name": scene}},
    }
    (directory / f"settings_{start:07d}.json").write_text(json.dumps(cfg))


def test_legacy_stage_requires_matching_settings_and_respects_resume(tmp_path):
    path = tmp_path / "metrics.jsonl"
    settings(tmp_path, 1)
    settings(tmp_path, 5, "toy_l2_8")
    log = board.Log(path)
    append(path, 1, level=12)
    assert board.latest_course(path) == {}
    s = log.report(100, set())["summary"]
    assert not {"toy_count", "stage", "curriculum_fixed", "geometry_weight"} & s.keys()
    for i, stage in enumerate(("walk", "brake", "full", "toys"), 2):
        append(path, i, level=i + 10 if i < 5 else 0)
        s = log.report(100, set())["summary"]
        assert s["stage"] == board.latest_course(path)["stage"] == stage
        assert s["toy_count"] == (4 if i == 5 else 0)
        assert s["curriculum_fixed"] == 0
        assert "curriculum_streak" not in s and "geometry_weight" not in s
    append(path, 6)
    s = log.report(100, set())["summary"]
    assert s["curriculum_fixed"] == 1 and s["begin"] == 6
    assert s["level"] == 2 and s["toy_count"] == 8
    assert board.latest_course(path) == {"stage": "toys", "level": 2, "toy_count": 8}


def test_snapshot_not_smoothed_or_carried_across_empty_window(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    common = {
        "stage": "toys",
        "level": 0,
        "curriculum_fixed": 0,
        "curriculum_window_size": 2048,
    }
    append(
        path,
        1,
        **common,
        curriculum_window_total=2047,
        curriculum_primary=0.8,
        curriculum_qualified=0.6,
        curriculum_streak=0,
        geometry_weight=0,
        rear_clean_min=0.05,
        strict_zero_collision=True,
    )
    append(
        path,
        2,
        **common,
        curriculum_window_total=0,
        curriculum_primary=None,
        curriculum_qualified=None,
        curriculum_streak=1,
        geometry_weight=1,
        rear_clean_min=None,
        strict_zero_collision=False,
    )
    s = log.report(100, set())["summary"]
    assert s["rows"] == 2 and s["curriculum_streak"] == 1
    assert s["geometry_weight"] == 1 and s["curriculum_window_total"] == 0
    assert s["strict_zero_collision"] == 0
    assert (
        not {"rear_clean_min", "curriculum_primary", "curriculum_qualified"} & s.keys()
    )


def test_rear_hit_coverage_and_lock_rates_use_distinct_denominators(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for i, (moving, tracked, hits, clean, error, episodes, qualified) in enumerate(
        [(4, 2, 2, 1, 8, 1, 1), (10, 8, 1, 1, 100, 3, 0), (6, 0, 0, 0, 0, 1, 0)], 1
    ):
        append(
            path,
            i,
            stage="toys",
            level=1,
            placement_moving_touchdowns=2 * moving,
            rear_moving_touchdowns=moving,
            rear_selected_tracked=tracked,
            rear_selected_hits_2cm=hits,
            rear_selected_clean_hits_2cm=clean,
            rear_selected_error_mm=error,
            lock_refused=2,
            lock_missed=1,
            lock_deferred=0,
            episodes=episodes,
            precision_qualified=qualified,
        )
    report = board.Log(path).report(100, set(board.WEIGHTED))
    s = report["summary"]
    assert s["rear_moving_touchdowns"] == 20 and s["rear_selected_tracked"] == 10
    assert s["rear_selected_coverage"] == 0.5 and s["rear_selected_hit_rate_2cm"] == 0.3
    assert s["rear_selected_clean_hits_2cm"] == 2
    assert s["rear_selected_clean_hit_rate_2cm"] == 0.2
    assert s["rear_clean_per_moving"] == 0.1 and s["rear_selected_error_mm"] == 81.6
    assert s["lock_refused_rate"] == 6 / 40 and s["lock_missed_rate"] == 3 / 40
    assert s["lock_deferred_rate"] == 0 and s["precision_qualified"] == 1 / 5
    assert report["points"][-1]["rear_clean_per_moving"] == 0
    assert "rear_selected_clean_hit_rate_2cm" not in report["points"][-1]


def test_cards_and_clipboard_explain_stage_gates_and_unknowns():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for inline dashboard rendering")
    source = (
        board.PAGE.read_text(encoding="utf-8")
        .split("<script>")[1]
        .split('$("pause").onclick')[0]
    )
    empty = {
        "stage": "full",
        "toy_count": 0,
        "geometry_weight": 0,
        "curriculum_fixed": 0,
        "curriculum_window_total": 128,
        "curriculum_window_size": 512,
        "curriculum_streak": 1,
        "curriculum_required": 2,
        "curriculum_primary": 0.75,
        "curriculum_primary_min": 0.85,
        "curriculum_qualified": 0.6,
        "curriculum_qualified_min": 0.85,
    }
    toy = {
        "stage": "toys",
        "toy_count": 4,
        "level": 0,
        "geometry_weight": 1,
        "strict_zero_collision": 1,
        "rear_clean_min": 0.05,
        "rear_moving_touchdowns": 3,
        "rear_selected_tracked": 0,
        "rear_selected_coverage": 0,
        "rear_clean_per_moving": 0,
        "curriculum_fixed": 0,
    }
    fixed = {
        "stage": "toys",
        "level": 0,
        "toy_count": 4,
        "curriculum_fixed": 1,
        "strict_zero_collision": 0,
    }
    runs = [
        {"name": "task", "summary": {"rows": 1, **s}} for s in (empty, toy, fixed, {})
    ]
    js = (
        f"const records = {json.dumps(runs)};"
        + """
        console.log(JSON.stringify([records.map(card), summaryText(records), tableText(records)]));
    """
    )
    cards, text, tsv = json.loads(
        subprocess.check_output([node], text=True, input=source + js)
    )
    for view in (cards[0], text):
        assert "空场全程 · 0 个玩具" in view and "几何监督关闭" in view
        assert "128 / 512 局" in view and "连续达标 1 / 2 窗" in view
        assert "75.0% / 85.0%" in view and "下一阶段 · L0 · 4 个玩具" in view
        assert "不能证明避玩具能力" in view
    for view in (cards[1], text, tsv):
        assert "后脚选点覆盖率" in view and "几何监督开启" in view
        assert "全部后脚运动落地数 ≥ 5.0%" in view
    assert "后脚未选中落点" in cards[1]
    assert "固定场景，不晋级" in cards[2] and "允许限额内的轻触" in cards[2]
    assert "逐局精准达标" not in cards[2] and "本窗口" not in cards[2]
    assert "阶段未知" in cards[3] and "几何监督未知" in cards[3]
    assert "0 个玩具" not in cards[3]
    assert "课程窗口已结算回合\t128" in tsv
    assert "几何监督阶段系数\t0\t1" in tsv
    assert "后脚 2 cm 无碰率（按运动落地）\t\t0" in tsv


def test_effective_geometry_and_lattice_support(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for i, f in enumerate([0.0, 0.25], start=1):
        append(
            path,
            i,
            stage="toys",
            level=0,
            geometry_weight=1,
            geometry_loss_coefficient=0.5,
            candidate_overlap_fraction=f,
            front_evidence_fraction=1,
            rear_evidence_fraction=f,
        )
    info = board.Log(path).report(100, set())["summary"]
    assert info["geometry_loss_coefficient"] == 0.5
    assert info["rear_evidence_fraction"] == info["candidate_overlap_fraction"] == 0.125
    assert info["front_evidence_fraction"] == 1
