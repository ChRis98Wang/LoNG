"""Mixed-course traffic, promotion, gate state and read-only browser outputs."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def row(iteration, counts=(1, 9, 3), **fields):
    walk, stop, toy = counts
    return {
        "iteration": iteration,
        "stage": "toys",
        "mixed_course": 1,
        "level": 0,
        "toy_count": 4,
        "mix_walk": 0.3,
        "mix_stop": 0.2,
        "mix_toy": 0.5,
        "collision_scale": 0.65,
        "active_walk": 0.6,
        "active_stop": 0.2,
        "active_toy": 0.2,
        "all_episodes": sum(counts),
        "walk_episodes": walk,
        "stop_episodes": stop,
        "episodes": toy,
        "toy_episodes": toy,
        "curriculum_window_total": 9,
        "curriculum_window_size": 2048,
        "curriculum_streak": 0,
        "curriculum_required": 2,
        "curriculum_fixed": 0,
        "odo_gain": 0,
        "odo_updates": 456,
        "odo_gate_passed": 0,
        "odo_target_gain": 0,
        "odo_gate_windows": 1,
        "odo_gate_delta": None,
        "odo_gate_ratio": 0.64,
        "odo_control_episodes": 0,
        "odo_probe_episodes": 0,
        **fields,
    }


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_weight_by_completed_episodes_per_task_and_last_snapshot(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rates = [
        "walk_reach_rate",
        "stop_settle_rate",
        "toy_reach_rate",
        "toy_zero_rate",
        "toy_settle_rate",
        "toy_failure_rate",
        "success_rate",
    ]
    write(
        path,
        {
            "iteration": 993,
            "stage": "toys",
            "level": 0,
            "toy_count": 4,
            "episodes": 100,
            "success_rate": 1,
        },
        row(994, **dict.fromkeys(rates, 1)),
        row(
            995,
            (9, 1, 9),
            odo_control_episodes=4,
            odo_probe_episodes=5,
            **dict.fromkeys(rates, 0),
        ),
        row(
            996,
            (0, 0, 0),
            active_walk=0.33,
            active_toy=0.47,
            odo_gate_passed=1,
            odo_gate_delta=0.05,
            odo_target_gain=0.5,
            odo_gate_windows=7,
            odo_control_episodes=129,
            odo_probe_episodes=120,
            **dict.fromkeys(rates, 1),
        ),
    )
    assert board.latest_course(path)["mixed_course"] == 1
    report = board.Log(path).report(100, {*rates, "active_toy", "odo_gate_delta"})
    s = report["summary"]
    assert s["rows"] == 3 and s["begin"] == 994 and s["excluded_rows"] == 1
    assert s["all_episodes"] == 32 and s["toy_episodes"] == s["episodes"] == 12
    assert s["walk_reach_rate"] == 0.1 and s["stop_settle_rate"] == 0.9
    assert all(s[k] == 0.25 for k in rates[2:])
    assert s["active_toy"] == 0.47 and s["mix_toy"] == 0.5
    assert s["odo_gate_passed"] == 1 and s["odo_target_gain"] == 0.5
    assert s["odo_control_episodes"] == 129 and s["odo_probe_episodes"] == 120
    assert s["odo_gate_delta"] == 0.05 and s["odo_gain"] == 0
    assert "odo_gate_delta" not in report["points"][0]
    assert not any(key in report["points"][-1] for key in rates)


def test_mixed_card_stage_guide_charts_and_clipboard():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for embedded monitor scripts")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    data = [
        row(1010, toy_reach_rate=0.23, toy_zero_rate=0.05, walk_reach_rate=0.12),
        row(
            1020,
            odo_gate_passed=1,
            odo_target_gain=0.5,
            odo_gate_windows=7,
            odo_control_episodes=129,
            odo_probe_episodes=120,
            odo_gain=0.25,
            odo_gate_delta=0.05,
        ),
    ]
    js = """
    const elements = {};
    const document = {getElementById: id => elements[id] ??= {}};
    runs = DATA.map((s,i) => ({id: String(i), name: 'task', age: 1, live: true,
        summary: {begin: 995, rows: 10, excluded_rows: 0, ...s}}));
    index.runs = runs.map(({summary, ...rest}) => ({...rest, ...summary}));
    tags();
    const legacy = [{name: "legacy", summary: {stage: "walk", toy_count: 0, rows: 1}}];
    console.log(JSON.stringify({cards:runs.map(card), text:summaryText(runs), tsv:tableText(runs),
        guide:elements.courseGuide.textContent, tags:elements.choices.innerHTML, groups,
        legacy:[tableText(legacy), summaryText(legacy), card(legacy[0])]}))
    """.replace("DATA", json.dumps(data))
    result = json.loads(subprocess.check_output([node], input=source + js, text=True))
    pending, passed = result["cards"]
    assert "混合课程 · L0 · 4 个玩具" in result["tags"]
    for view in (pending, result["text"], result["tsv"], result["guide"]):
        assert "并行训练" in view and "仅当前等级的玩具回合" in view
        assert "空场行走 → 短程停车" not in view
    for view in (result["text"], result["tsv"], pending):
        assert "闭环试验未开启" in view and "2 s 误差比 0.64" in view
        assert "碰撞惩罚系数" in view
    assert "玩具晋级窗口 9 / 2,048" in pending and "零碰成功 5.0%" in pending
    assert "上轮闭环到达率差（试验 − 对照） —" in pending
    assert "目标占比" in pending and "轮末实际" in pending
    assert "玩具到达 23.0%" in pending
    assert "主增益 0.25" in passed and "验证通过" not in passed
    for view in (passed, result["tsv"], result["text"]):
        assert "闭环试验中" in view and "试验组增益 0.50" in view
        assert "对照组 129 / 256 局" in view and "试验组 120 / 256 局" in view
        assert "+5.0 个百分点" in view
    assert "上轮玩具闭环到达率差（试验 − 对照）\t\t0.05" in result["tsv"]
    assert "玩具结算回合\t3\t3" in result["tsv"]
    assert "玩具到达率　23.0%" in result["text"]
    assert all("混合课程" not in value for value in result["legacy"])
    for group in result["groups"].values():
        assert set(group) <= board.COLUMNS | board.DERIVED
