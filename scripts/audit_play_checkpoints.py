"""Read LoNG toy checkpoint metadata on CPU and print a copyable TSV table.

Run python scripts/audit_play_checkpoints.py [checkpoint.pt | directory ...].
Paths default to the current directory. No simulator or display is required.
"""

import argparse
import pickle
import runpy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from long_t1.isaac.toy_world import (
    ALL_TOY_SCENES,
    BOOTSTRAP_SCENES,
    TOY_COUNTS,
    TOY_SCENES,
    scene_stage,
)

# mdp.__init__ registers Isaac Lab terms. Use only its NumPy scheduling module.
_tier = runpy.run_path(str(ROOT / "long_t1/isaac/mdp/toy_dr.py"))["tier_for_toy_count"]
STAGES = {"walk": "空场行走", "brake": "空场停车", "full": "空场全程", "toys": "玩具"}
HEADERS = (
    "路径",
    "Actor轮",
    "方法/控制",
    "场景模式",
    "保存阶段",
    "玩具数",
    "几何监督配置",
    "当前窗口",
    "连续达标",
    "升阶门槛",
    "GRU更新/增益",
    "窗内双指标",
)


def _progress(state, stage, count):
    total = state.get("_window_total", "?")
    required = state.get("consecutive_promote", "?")
    streak = f"{state.get('_promote_streak', '?')}/{required}"
    if stage == "toys":
        tier = _tier(count, progressive_dr=state.get("progressive_dr", True))
        threshold = f"站稳≥{tier.reach_target:g} 合格成功≥{tier.light_touch_target:g}"
        size = state.get("min_window_episodes", "?")
        if count == TOY_COUNTS[-1]:
            threshold = "最高级"
    else:
        size = state.get("stage_window_episodes", "?")
        if stage == "walk":
            threshold = f"到达未败≥{state.get('walk_reach_rate', '?')} 失败≤{state.get('walk_max_failure_rate', '?')}"
        else:
            threshold = f"站稳及合格成功均≥{state.get(stage + '_settle_rate', '?')}"
    return f"{total}/{size}", streak, threshold


def summary(data):
    cfg = data.get("config", {})
    if "toy" not in cfg:
        raise ValueError("缺少 T1 玩具任务配置")
    state = data.get("curriculum", {})
    name = cfg["toy"].get("scene", {}).get("name")
    mode = "固定" if name in ALL_TOY_SCENES else "未知"
    if name == "curriculum":
        mode = "课程"
        level = state.get("level")
        name = (
            ALL_TOY_SCENES[level]
            if type(level) is int and 0 <= level < len(ALL_TOY_SCENES)
            else None
        )

    ppo = cfg.get("ppo", {})
    if "pff" in cfg or "placement" in cfg:
        method = "pff15" if "pff" in cfg else cfg["placement"]["method"]
        weight = ppo.get("placement_weight", 0.5)
    else:
        weight = ppo.get("risk_field", 0.25)
        method = "risk" if weight else "无风险头"
    actor = f"{method}/{cfg.get('foothold_control', 'free')}"
    gru = "—"
    if "gru_odom" in data or "gru_odom" in cfg:
        gru = f"{data.get('gru_odom', {}).get('updates', '?')}/{cfg.get('gru_odom', {}).get('gain', '?')}"

    count = stage_name = geometry = "未知"
    window = streak = threshold = "—"
    if name in ALL_TOY_SCENES:
        stage = scene_stage(name)
        count = 0 if name in BOOTSTRAP_SCENES else TOY_COUNTS[TOY_SCENES.index(name)]
        stage_name = STAGES[stage] + (f" L{TOY_SCENES.index(name)}" if count else "")
        geometry = "开" if count and weight > 0 else "关"
        if mode == "课程":
            window, streak, threshold = _progress(state, stage, count)
            limits = cfg["toy"].get("curriculum", {})
            minimum = limits.get("rear_clean_min")
            if stage == "toys" and minimum is not None:
                threshold = threshold.replace("合格成功", "精准达标")
                threshold += f" (零碰站稳且后足无碰2cm/运动落地≥{minimum:.1%})"
            elif stage == "toys" and limits.get("strict_zero_collision"):
                threshold = threshold.replace("合格成功", "零碰站稳")
    current = "—"
    total = state.get("_window_total", 0)
    if mode == "课程" and name in ALL_TOY_SCENES and total and total > 0:
        first, second = state.get("_window_reached"), state.get("_window_light_touch")
        if first is not None and second is not None:
            current = (
                f"到达未败{first / total:.1%} 失败{1 - second / total:.1%}"
                if stage == "walk"
                else f"站稳{first / total:.1%} 合格成功{second / total:.1%}"
            )
    if "精准达标" in threshold:
        current = current.replace("合格成功", "精准达标")
    return (
        data.get("iteration", "?"),
        actor,
        mode,
        stage_name,
        count,
        geometry,
        window,
        streak,
        threshold,
        gru,
        current,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", default=[Path(".")])
    args = parser.parse_args(argv)
    files = {}
    for path in args.paths:
        for item in sorted(path.rglob("*.pt")) if path.is_dir() else [path]:
            files.setdefault(item.resolve(), item)
    if not files:
        parser.error("没有找到 .pt 检查点")
    print(
        "仅显示 Actor 存档阶段和该阶段的监督配置，不能证明已学会避碰。GRU 旁路保留原 Actor 课程，回放场景另设。"
    )
    print(*HEADERS, sep="\t")
    failed = False
    for path in files.values():
        try:
            info = summary(torch.load(path, map_location="cpu", weights_only=True))
        except (
            OSError,
            EOFError,
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            LookupError,
        ) as exc:
            print(
                f"{path} 读取失败 {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}",
                file=sys.stderr,
            )
            failed = True
            continue
        print(path, *info, sep="\t")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
