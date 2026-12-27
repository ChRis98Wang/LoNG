"""Render monitor controls, course cards and clipboard in Node without a live server."""

import json
import shutil
import subprocess

import pytest

from scripts import monitor_long as board


def render(*summaries):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for dashboard rendering")
    source = board.PAGE.read_text().split("<script>")[1].split('$("pause").onclick')[0]
    js = """
        const elements = {};
        const document = {getElementById: id => elements[id] ??= {}};
        runs = DATA.map((s, i) => ({
            id: String(i), name: 'test', age: 1, live: true,
            summary: {begin:1, iteration:120, rows:120, excluded_rows:0, ...s}
        }));
        index.runs = runs.map(({summary, ...other}) => other);
        tags();
        console.log(JSON.stringify({
            cards: runs.map(card), tags: elements.choices.innerHTML,
            tsv: tableText(runs), summary: summaryText(runs), groups,
        }));
    """.replace("DATA", json.dumps(summaries))
    return json.loads(subprocess.check_output([node], text=True, input=source + js))


def test_current_stage_and_gate_are_visible_on_cards_and_clipboard():
    result = render(
        {
            "stage": "brake",
            "toy_count": 0,
            "curriculum_fixed": 0,
            "curriculum_stage_episodes": 1234,
            "curriculum_stage_limit": 16384,
            "curriculum_forced_total": 0,
            "curriculum_window_size": 512,
            "curriculum_window_total": 210,
            "curriculum_streak": 1,
            "curriculum_required": 2,
            "spatial_ttl_s": 8,
        },
        {
            "stage": "toys",
            "level": 3,
            "toy_count": 12,
            "curriculum_fixed": 0,
            "curriculum_stage_episodes": 3,
            "curriculum_stage_limit": 0,
            "curriculum_forced_total": 2,
            "odo_gain": 0,
            "odo_updates": 15,
        },
    )
    first, second = result["cards"]
    assert 'aria-current="step">短程停车' in first
    assert 'aria-current="step">L3 · 12 个玩具' in second
    assert "空间记忆 8 s" in first
    assert "下一等级 · L4 · 16 个玩具" in second
    assert "短程刹停 · 0 个玩具" in result["tags"]
    assert "L3 · 12 个玩具" in result["tags"]
    assert "监督更新 15" in second and "KL 早停率" in second
    for view in (first, result["summary"]):
        assert "1,234 / 16,384 局" in view
        assert "210 / 512 局" in view and "连续达标 1 / 2 窗" in view
    for view in (second, result["summary"]):
        assert "累计 2 次到上限转场，未达到晋级门槛" in view
        assert "3 局（不限）" in view
    for view in (result["summary"], result["tsv"]):
        assert "【短程停车】" in view and "【L3 · 12 个玩具】" in view
    assert "本阶段结算上限（0 表示不限）\t16384\t0" in result["tsv"]


def test_joint_gru_card_shows_all_horizons_and_leaves_legacy_ppo_alone():
    metrics = {"odo_updates": 4, "odo_gain": 0}
    for h in board.ODO_HORIZONS:
        metrics[f"odo_base_xy_{h}_m"] = h / 1000
        metrics[f"odo_gru_xy_{h}_m"] = h / 5000
        metrics[f"odo_n_{h}"] = 700 - h
    joint, legacy = render(metrics, {})["cards"]
    for h in board.ODO_HORIZONS:
        assert (
            f"<tr><td>{h / 50:g} s</td><td>{h / 1000:.4f}</td>"
            f"<td>{h / 5000:.4f}</td><td>{700 - h}</td></tr>"
        ) in joint
    assert "KL 早停率" in joint and "增益 0（旁路）" in joint
    assert 'class="odo"' not in legacy


def test_frozen_gru_shows_actual_scene_without_policy_gates_or_warnings():
    result = render(
        {
            "stage": "toys",
            "level": 0,
            "toy_count": 4,
            "curriculum_fixed": 1,
            "odo_only": 1,
            "odo_gain": 0,
            "odo_updates": 120,
            "actor_iteration": 11820,
            "odo_loss": 0.03,
            "seconds": 1.5,
            "odo_n_100": 200,
            "odo_base_xy_100_m": 0.0539,
            "odo_gru_xy_100_m": 0.0202,
            "odo_n_300": 87,
            "odo_base_xy_300_m": 0.1413,
            "odo_gru_xy_300_m": 0.0822,
            "odo_n_400": 0,
        }
    )
    card = result["cards"][0]
    assert "GRU 采样 · L0 · 4 个玩具" in result["tags"]
    assert "增益 0（旁路）" in card and "11,820" in card
    assert "<tr><td>8 s</td><td>—</td><td>—</td><td>0</td></tr>" in card
    for view in (card, result["summary"], result["tsv"]):
        assert "L0 · 4 个玩具" in view and "固定采样，不参与晋级" in view
        assert (
            "0.0539" in view
            and "0.0202" in view
            and "0.1413" in view
            and "0.0822" in view
        )
        assert "KL" not in view and "晋级窗口未记录" not in view
    assert "8 s 有效验证片段数\t0" in result["tsv"]
    assert "GRU 平移误差 · 6 s · m\t0.0822" in result["tsv"]
    for group in result["groups"].values():
        assert set(group) <= board.COLUMNS | board.DERIVED
