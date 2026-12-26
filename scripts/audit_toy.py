"""Print copyable per-run diagnostics from completed iterations or evaluation JSON."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean


def newest(path):
    """Reverse JSONL scan, including only complete newline-terminated records."""
    with path.open("rb") as f:
        offset = f.seek(0, 2)
        pending = b""
        tail = True
        while offset:
            size = min(1 << 18, offset)
            offset -= size
            f.seek(offset)
            parts = (f.read(size) + pending).split(b"\n")
            pending = parts[0]
            for line in reversed(parts[1:]):
                if not tail and line.strip():
                    yield json.loads(line)
                tail = False
        if pending.strip() and not tail:
            yield json.loads(pending)


def window(folder, samples, end=None):
    metrics, total = [], 0
    for row in newest(folder / "metrics.jsonl"):
        i = row["iteration"]
        if end is not None and i > end:
            continue
        if metrics and i != metrics[-1]["iteration"] - 1:
            raise ValueError("iteration gap or duplicate; select a continuous window")
        if not metrics and end is not None and i != end:
            raise ValueError("requested end iteration missing")
        metrics.append(row)
        total += row["samples"]
        if total >= samples:
            break
    if total != samples:
        raise ValueError(f"requested {samples} samples, got {total}; choose whole rollouts")
    start = metrics[-1]["iteration"]
    last = metrics[0]["iteration"]
    episodes = []
    if (folder / "episodes.jsonl").exists():
        for row in newest(folder / "episodes.jsonl"):
            if row["iteration"] < start:
                break
            if row["iteration"] <= last:
                episodes.append(row)
    counts = Counter(row["iteration"] for row in episodes)
    if any(counts[m["iteration"]] != m["episodes"] for m in metrics):
        raise ValueError("episode counts do not match metrics; check partial or duplicated iterations")
    return metrics, episodes


def stage_rows(folder, stage, count=1024, end=None):
    """Read the latest complete episode rows for this stage only, oldest first."""
    if count < 1:
        raise ValueError("count must be positive")
    last = next((r["iteration"] for r in newest(folder / "metrics.jsonl")
                 if end is None or r["iteration"] <= end), None)
    if last is None or not (folder / "episodes.jsonl").exists():
        return []
    rows = []
    for row in newest(folder / "episodes.jsonl"):
        if row["iteration"] > last:
            continue
        scene = row.get("scene", "")
        label = row.get("stage") or (scene.removeprefix("toy_empty_")
                                     if scene.startswith("toy_empty_") else "toys")
        if label == stage:
            rows.append(row)
            if len(rows) == count:
                break
    return rows[::-1]


def stage_report(rows, stage, count):
    """Rolling windows for diagnosis, independent of the curriculum counter."""
    print(f"阶段 {stage}  已取 {len(rows)}/{count} 局，按回合所属阶段分组。滚动窗口仅用于诊断。")
    for start in range(0, len(rows), 512):
        part = rows[start:start + 512]
        entered = sum(r["reached"] for r in part)
        failed = sum(r["reason"] == "failure" for r in part)
        settled = sum(r["settled"] for r in part)
        survived = sum(r["reached"] and r["reason"] != "failure" for r in part)
        print(f"轮次 {part[0]['iteration']}–{part[-1]['iteration']}  n={len(part)}  "
              f"到达 {entered/len(part):.2%}  到达且未失败 {survived/len(part):.2%}  "
              f"站稳 {settled/len(part):.2%}  失败 {failed/len(part):.2%}")
    report(rows)


def avg(values):
    a = [x for x in values if x is not None]
    return f"{fmean(a):.5g}" if a else "—"


def totals(rows, key):
    c = Counter()
    for row in rows:
        c.update(row[key])
    return dict(c)


def check_goal(r):
    goal = (r["goal_x_m"], r["goal_y_m"])
    if "goal" in r and math.dist(r["goal"], (*goal, r["goal_yaw_rad"])) > 1e-5:
        return False
    for key in ("closest", "first_entry", "first_capture"):
        v = r[key]
        if v is None:
            continue
        d = math.dist(goal, (v["base_x_m"], v["base_y_m"]))
        if abs(d - v["distance_m"]) > 1e-5:
            return False
        if key != "closest" and (v["base_x_m"] < goal[0] - 0.15 - 1e-6 or d > r["position_tolerance_m"] + 1e-6):
            return False
        if key == "first_capture" and abs(v["heading_rad"]) > r["yaw_tolerance_rad"] + 1e-6:
            return False
    return (
        r["reached"] == bool(r["first_entry"])
        and r["captured"] == bool(r["first_capture"])
        and r["min_distance_m"] <= r["distance_m"] + 1e-5
    )


def report(rows, metrics=()):
    if metrics:
        n = sum(m["samples"] for m in metrics)
        seconds = sum(m["collect_s"] + m["update_s"] for m in metrics)
        stops = [m for m in metrics if m["kl_stop"]]
        recorded = [m for m in stops if m.get("stop_kl") is not None]
        print(
            f"轮次 {metrics[-1]['iteration']}–{metrics[0]['iteration']}  采样 {n:,}  总步/秒 {n / max(seconds, 1e-9):.0f}"
        )
        print(
            f"早停 {len(stops)}/{len(metrics)}  拒绝批有记录 {len(recorded)}  "
            f"触发 KL {avg(m['stop_kl'] for m in recorded)}  解析 KL {avg(m.get('stop_exact_kl') for m in recorded)}"
        )
        print(
            "每轮更新",
            avg(m["optimizer_steps"] for m in metrics),
            "首批 KL",
            avg(m.get("first_kl") for m in metrics),
        )
        if all("accepted_samples" in m for m in metrics):
            a = sum(m["accepted_samples"] for m in metrics)
            print(f"采纳样本含重复 {a:,}  有效遍数 {a / n:.3f}  采纳/秒 {a / max(seconds, 1e-9):.0f}")
    print(
        "结算",
        len(rows),
        "场景",
        dict(Counter(r["scene"] for r in rows)),
        "原因",
        dict(Counter(r["reason"] for r in rows)),
    )
    if not rows:
        return
    print("到达 / 航向达标 / 站稳", *(sum(r[k] for r in rows) for k in ("reached", "captured", "settled")))
    print(
        "终局距离 m", avg(r["distance_m"] for r in rows), "碰撞事件/局", avg(r["toy_events"] for r in rows)
    )
    t = sum(r.get("placement_tracked", 0) for r in rows)
    if t:
        print(
            f"几何参考点 {int(t)} 次  误差 {100 * sum(r['placement_error_sum_m'] for r in rows) / t:.2f} cm"
            f"  2cm 命中 {sum(r['placement_hits_2cm'] for r in rows) / t:.2%}"
        )
    if any("lock_at_release" in r for r in rows):
        print("离地已选 / 延迟选点 / 拒选 / 未匹配",
              *(sum(r.get(k, 0) for r in rows)
                for k in ("lock_at_release", "lock_deferred", "lock_refused", "lock_missed")))
    if any("rear_moving_touchdowns" in r for r in rows):
        print("后轮移动落地 / 已选 / 命中 / 无碰命中",
              *(int(sum(r.get(k, 0) for r in rows)) for k in
                ("rear_moving_touchdowns", "rear_selected_tracked", "rear_selected_hits_2cm",
                 "rear_selected_clean_hits_2cm")))
    details = [r for r in rows if "first_entry" in r]
    print(f"逐回合诊断覆盖 {len(details)}/{len(rows)}。以下仅统计有记录的回合，原因可重叠。")
    if not details:
        return
    entered = [r for r in details if r["first_entry"]]
    captured = [r for r in details if r["first_capture"]]
    print(
        "目标或距离核对异常",
        sum(not check_goal(r) for r in details),
        "平均最近距离 m",
        avg(r["min_distance_m"] for r in details),
        "机身曾过 1m",
        sum(r["audit_peak_x_m"] >= 1 for r in details),
    )
    for key, group in (("first_entry", entered), ("first_capture", captured)):
        if not group:
            continue
        late = sum(r[key]["remaining_s"] + 1e-6 < (r["hold_required_ticks"] - 1) * 0.02 for r in group)
        print(
            key,
            len(group),
            "剩余秒数均值",
            avg(r[key]["remaining_s"] for r in group),
            "时间不足",
            late,
            "已失去碰撞资格",
            sum(not r[key]["eligible"] for r in group),
            "仍有移动指令",
            sum(r[key]["moving"] for r in group),
            "里程计误差 m",
            avg(r[key]["odom_error_m"] for r in group),
        )
    if entered:
        print("到达后连续停稳至少 0.5 / 1 / 1.5 / 2 秒的回合数",
              *(sum(r["longest_hold_s"] >= t for r in entered) for t in (0.5, 1, 1.5, 2)))
        print(
            "到达后最长连续停稳 s 均值",
            avg(r["longest_hold_s"] for r in entered),
            "最大",
            max(r["longest_hold_s"] for r in entered),
            "从未起计",
            sum(not r["longest_hold_s"] for r in entered),
        )
        print("到达后各条件不满足的拍数", totals(entered, "blocked_ticks_after_entry"))
        print(
            "连续计时中断次数", sum(r["hold_breaks"] for r in entered), totals(entered, "hold_break_causes")
        )
        print(
            "姿态达标拍数 / 仍要求移动 / 碰撞失格",
            *(
                sum(r[k] for r in entered)
                for k in ("pose_ticks", "moving_in_pose_ticks", "ineligible_pose_ticks")
            ),
        )
    print("失败原因", totals(details, "failure_causes"))
    exposed = [
        r for r in details if r.get("min_foot_toy_gap_m") is not None and r["min_foot_toy_gap_m"] <= 0.01
    ]
    print(
        "足端与玩具几何间隙 ≤1cm 的回合",
        len(exposed),
        "其中残差峰值为零",
        sum(r["residual_peak_n"] == 0 for r in exposed),
    )
    print(
        "净力 / 地面 / 残差峰值 N",
        *(round(max(r[k] for r in details), 3) for k in ("net_peak_n", "floor_peak_n", "residual_peak_n")),
        "超阈值与事件有无不一致",
        sum(bool(r["toy_over_threshold_ticks"]) != bool(r["toy_events"]) for r in details),
    )
    sampled = [r for r in details if "placement_trace" in r]
    if sampled:
        print("落足抽样回合", len(sampled), "超限遗漏", sum(r["trace_overflow"] for r in sampled))
        for leg in ("FL", "FR", "RL", "RR"):
            swings = [p for r in sampled for p in r["placement_trace"] if p["foot"] == leg and p["moving"]]
            picks = [p for p in swings if "candidate_error_m" in p]
            active = sum(p.get("at_lock", p["at_release"])["phase_weight"] > 0 for p in picks)
            print(
                leg,
                f"移动摆动 {len(swings)}  有选点 {len(picks)}  计分点对应相位门开启且有选点 {active}",
                "选点误差 m",
                avg(p["candidate_error_m"] for p in picks),
                "选点变化 m",
                avg(p.get("candidate_shift_m") for p in picks),
                "触地前关节目标 FK 偏差 m",
                avg(p["impact_fk_error_m"] for p in swings),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path, help="toy run directories or evaluation JSON files")
    window_args = p.add_mutually_exclusive_group()
    window_args.add_argument("--samples", type=int)
    window_args.add_argument("--stage", choices=("walk", "brake", "full", "toys"))
    p.add_argument("--recent-episodes", type=int, help="Last N episodes of --stage (default 1024)")
    p.add_argument("--end", type=int, help="last training iteration, inclusive")
    args = p.parse_args()
    if args.recent_episodes is not None and (not args.stage or args.recent_episodes < 1):
        p.error("--recent-episodes requires --stage and a positive count")
    for path in args.runs:
        print(f"\n【{path}】")
        if args.stage:
            if not path.is_dir():
                p.error("--stage expects training directories")
            n = args.recent_episodes or 1024
            stage_report(stage_rows(path, args.stage, n, args.end), args.stage, n)
        elif path.is_dir():
            metrics, rows = window(path, 8192000 if args.samples is None else args.samples, args.end)
            report(rows, metrics)
        else:
            report(json.loads(path.read_text(encoding="utf8"))["episodes"])


if __name__ == "__main__":
    main()
