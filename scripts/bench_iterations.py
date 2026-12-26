"""Summarise comparable, completed rollout windows. Print only, never modify a run."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import fmean, median

from scripts.audit_toy import newest


def read_window(folder, count, end=None):
    rows = list(
        islice(
            (
                r
                for r in newest(folder / "metrics.jsonl")
                if end is None or r["iteration"] <= end
            ),
            count,
        )
    )
    if len(rows) != count:
        raise ValueError(f"{folder} has only {len(rows)} completed iterations")
    if end is None:
        end = rows[0]["iteration"]
    if any(r["iteration"] != end - i for i, r in enumerate(rows)):
        raise ValueError("Incomplete or duplicated iteration range")
    return rows


def signature(row):
    return tuple(
        row.get(k)
        for k in (
            "method",
            "stage",
            "level",
            "steps",
            "num_envs",
            "samples",
            "optimizer_steps_planned",
        )
    ) + (row.get("foothold_control", "free"),)


def describe(rows):
    collect = [r["collect_s"] for r in rows]
    update = [r["update_s"] for r in rows]
    total = [a + b for a, b in zip(collect, update, strict=True)]
    samples = sum(r["samples"] for r in rows)
    accepted = (
        sum(r["accepted_samples"] for r in rows)
        if all("accepted_samples" in r for r in rows)
        else None
    )
    wall = [
        r["previous_iter_wall_s"]
        for r in rows[:-1]
        if r.get("previous_iter_wall_s") is not None
    ]
    print(
        f"轮次 {rows[-1]['iteration']}–{rows[0]['iteration']}  样本 {samples:,}  "
        f"阶段 {dict(Counter(r.get('stage', '?') for r in rows))}"
    )
    print(
        f"每轮均值 {fmean(total):.3f} s  中位 {median(total):.3f} s  "
        f"采样 {fmean(collect):.3f} s  PPO {fmean(update):.3f} s  {samples / sum(total):,.0f} 步/s"
    )
    if wall:
        print(
            f"相邻轮起点间隔含日志与存盘  均值 {fmean(wall):.3f} s  中位 {median(wall):.3f} s  n={len(wall)}"
        )
    print(
        f"每轮采纳 {fmean(r['optimizer_steps'] for r in rows):.2f} 次  "
        f"KL 早停 {sum(r['kl_stop'] for r in rows)}/{len(rows)}"
    )
    if accepted is not None:
        print(
            f"有效遍数 {accepted / samples:.3f}  采纳样本 {accepted / sum(total):,.0f}/s（含重复）"
        )
    for key, label in (
        ("policy", "策略"),
        ("env", "环境"),
        ("tof", "  其中 ToF"),
        ("terrain", "  其中地形真值"),
        ("reset", "结算快照与状态复位"),
        ("bootstrap", "终值估计"),
    ):
        values = [
            r[f"profile_{key}_ms"]
            for r in rows
            if r.get(f"profile_{key}_ms") is not None
        ]
        if values:
            print(f"{label}  {fmean(values):.2f} ms  n={len(values)}")
    peak = [r["peak_reserved_mib"] for r in rows if "peak_reserved_mib" in r]
    if peak:
        print(f"PyTorch 峰值保留 {max(peak):,} MiB")


def paired(before, after):
    """Match common iteration, method, stage, budget, update count and KL stop."""
    other = {r["iteration"]: r for r in after}
    pairs = []
    for row in before:
        second = other.get(row["iteration"])
        if second is None or signature(row) != signature(second):
            continue
        if any(
            row.get(k) != second.get(k)
            for k in ("optimizer_steps", "kl_stop", "accepted_samples")
        ):
            continue
        pairs.append(tuple(r["collect_s"] + r["update_s"] for r in (row, second)))
    if not pairs:
        print("没有同轮次、同配置、同更新量的配对，跳过速度比。")
        return
    a, b = map(median, zip(*pairs, strict=True))
    print(
        f"匹配轮数 {len(pairs)}/{len(before)}  采样与更新合计中位 {a:.3f} → {b:.3f} s  用时变化 {b / a - 1:+.1%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    windows = []
    for path in args.runs:
        print(f"\n【{path}】")
        rows = read_window(path, args.last, args.end)
        describe(rows)
        windows.append(rows)
    if len(windows) == 2:
        paired(*windows)


if __name__ == "__main__":
    main()
