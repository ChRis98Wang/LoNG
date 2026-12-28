"""Print copyable per-run diagnostics from completed iterations or evaluation JSON."""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median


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


def episode_stage(row):
    """Recover stage for older rows saved before explicit stage labels."""
    scene = row.get("scene", "")
    return row.get("park_phase") or row.get("stage") or (
        scene.removeprefix("toy_empty_") if scene.startswith("toy_empty_") else "toys"
    )


def window(folder, samples, end=None, *, iterations=None, include_drills=False):
    if iterations is not None:
        if iterations < 1 or samples is not None:
            raise ValueError("select a positive iteration window or a sample count")
    elif samples < 1:
        raise ValueError("samples must be positive")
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
        if len(metrics) == iterations or (samples is not None and total >= samples):
            break
    if iterations is not None and len(metrics) != iterations:
        raise ValueError(f"requested {iterations} iterations, got {len(metrics)}")
    if samples is not None and total != samples:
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
    # Park latches a phase at each lane reset. Older lanes completing
    # after a transition are logged, but excluded from the new phase rates.
    phases = {m["iteration"]: m["park_phase"] for m in metrics if "park_phase" in m}
    drill_rows = []
    if phases:
        episodes = [r for r in episodes if r["iteration"] not in phases
                    or r.get("park_phase") == phases[r["iteration"]]]
        drill_rows = [r for r in episodes if r.get("park_drill")]
        drills = Counter(r["iteration"] for r in drill_rows)
        episodes = [r for r in episodes if not r.get("park_drill")]
        active = Counter(r["iteration"] for r in episodes)
        for m in metrics:
            i = m["iteration"]
            if i in phases and (active[i] != m["episodes"]
                                or drills[i] != m.get("park_drill_episodes", 0)
                                or counts[i] - active[i] - drills[i] != m.get("park_excluded_episodes", 0)):
                raise ValueError(f"Park phase episode counts do not match at iteration {i}")
        counts = active
    # Mixed training writes every lane to episodes.jsonl. Only toy lanes
    # contribute to the standard episode rates and metrics["episodes"].
    mixed = [m for m in metrics if m.get("mixed_course") == 1]
    for m in metrics:
        expected = m.get("all_episodes") if m.get("mixed_course") == 1 else m["episodes"]
        if counts[m["iteration"]] != expected:
            raise ValueError("episode counts do not match metrics; check partial or duplicated iterations")
    if mixed:
        episodes = [r for r in episodes if episode_stage(r) == "toys"]
        toys = Counter(row["iteration"] for row in episodes)
        for m in mixed:
            if toys[m["iteration"]] != m["episodes"] or m.get("toy_episodes", m["episodes"]) != m["episodes"]:
                raise ValueError("toy episode counts do not match mixed metrics")
    return metrics, episodes + drill_rows if include_drills else episodes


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
        if episode_stage(row) == stage and not row.get("park_drill", False):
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


def contact_report(rows):
    """Compare overlapping terminal labels and sampled poses without imputing older logs."""
    labelled = [r for r in rows if "failure_causes" in r]
    nonfoot = [r for r in labelled if "nonfoot_contact" in r["failure_causes"]]
    lane = [r for r in labelled if "lane_exit" in r["failure_causes"]]
    if labelled:
        both = sum("lane_exit" in r["failure_causes"] for r in nonfoot)
        print(f"终止标签覆盖 {len(labelled)}/{len(rows)} 局  非足接触 {len(nonfoot)}  "
              f"驶离赛道 {len(lane)}  同时触发 {both}  不含非足接触的越界 {len(lane) - both}")
        variants = defaultdict(Counter)
        for r in labelled:
            if r.get("layout_variant") is not None:
                counts = variants[r.get("scene"), r["layout_variant"]]
                counts["episodes"] += 1
                counts.update(set(r["failure_causes"]))
        if variants:
            print("场景与变体  回合 / 非足接触 / 越界（同变体可有不同平移）")
            for (scene, variant), counts in sorted(variants.items(), key=lambda item: str(item[0])):
                print(f"  {scene} #{variant}  {counts['episodes']} / {counts['nonfoot_contact']} / {counts['lane_exit']}")
    if not any("nonfoot_triggers" in r or "first_toy_contact" in r or "failure_pose_trace" in r for r in rows):
        print("缺少逐刚体触发、首次接触和终止姿态记录。")
        return

    timed = [r for r in rows if "first_toy_contact" in r]
    touched = [r for r in timed if r["first_toy_contact"] is not None]
    delays = [r["duration_s"] - r["first_toy_contact"]["time_s"] for r in touched
              if r.get("reason") == "failure" and "duration_s" in r]
    if timed:
        print(f"玩具接触按非地面残差判定  时间记录覆盖 {len(timed)}/{len(rows)} 局  "
              f"有接触 {len(touched)}  首次接触均值 s {avg(r['first_toy_contact']['time_s'] for r in touched)}  "
              f"首次接触至失败均值 s {avg(delays)}（{len(delays)} 局）")
        lane_timed = [r for r in lane if "first_toy_contact" in r]
        if lane_timed:
            print(f"越界前未记录玩具接触 {sum(r['first_toy_contact'] is None for r in lane_timed)}/{len(lane_timed)} 局")

    detailed = [r for r in nonfoot if r.get("nonfoot_triggers")]
    if nonfoot:
        print(f"非足触发明细覆盖 {len(detailed)}/{len(nonfoot)} 局。floor 为地面，toy 有直接接触记录，"
              "nonfloor_residual 仅有残差，对象未确认。")
    if detailed:
        rules = Counter()
        pairs = defaultdict(list)
        poses = defaultdict(list)
        for r in detailed:
            triggers = r["nonfoot_triggers"]
            rules.update(sorted({event["rule"] for event in triggers}))
            trace = r.get("failure_pose_trace") or []
            for event in triggers:
                key = event["rule"], event["link"], event["object"]
                pairs[key].append(event)
                if len(trace) >= 2 and math.isclose(trace[-1]["time_s"] - trace[-2]["time_s"], 0.02):
                    poses[key].append((trace[-2], trace[-1]))
        print("各规则涉及局数（可重叠）", dict(rules))
        print("前 8 组  规则 / 刚体 / 触发对象  触发数  首次触发力中位 / 同刚体通道最大峰值 N  阈值 N  首次触发时间中位 s")
        for (rule, link, obj), events in sorted(pairs.items(), key=lambda p: (-len(p[1]), p[0]))[:8]:
            thresholds = sorted({e["threshold_n"] for e in events})
            print(f"{rule} / {link} / {obj}  {len(events)}  "
                  f"{median(e['force_n'] for e in events):.2f} / {max(e['peak_n'] for e in events):.2f}  "
                  f"{'/'.join(f'{n:g}' for n in thresholds)}  {median(e['time_s'] for e in events):.4f}")
            snapshots = poses[rule, link, obj]
            if snapshots:
                print(f"  终止前 20 ms → 终止  {len(snapshots)} 局  倾角中位 ° "
                      f"{median(a['tilt_deg'] for a, b in snapshots):.1f} → {median(b['tilt_deg'] for a, b in snapshots):.1f}  "
                      f"高度中位 m {median(a['height_m'] for a, b in snapshots):.3f} → {median(b['height_m'] for a, b in snapshots):.3f}")
        row, event = max(((r, e) for r in detailed for e in r["nonfoot_triggers"]), key=lambda p: p[1]["peak_n"])
        path = event.get("partner_path")
        partner = f"  触发形状 {path}" if path else ""
        if "peak_object" in event:
            partner += f"  峰值对象 {event.get('peak_partner_path', event['peak_object'])}"
        peak_time = event.get("peak_time_s")
        peak_at = f"  峰值时间 {peak_time:.4f} s" if peak_time is not None else ""
        print(f"峰值最大样本  轮次 {row.get('iteration', '—')}  环境 {row.get('env', '—')}  变体 {row.get('layout_variant', '—')}  "
              f"{event['rule']} / {event['link']} / {event['object']}  "
              f"首次触发 {event['time_s']:.4f} s  物理子步 {event['substep']}  "
              f"触发力 {event['force_n']:.2f} N  峰值 {event['peak_n']:.2f} N{peak_at}{partner}")
        trace = row.get("failure_pose_trace") or []
        if trace and all("roll_deg" in p and "pitch_deg" in p for p in trace):
            print("该局快照（时间 s / 横滚 ° / 俯仰 ° / 离地高度 m）",
                  " → ".join(f"{p['time_s']:.3f} / {p['roll_deg']:.1f} / {p['pitch_deg']:.1f} / {p['height_m']:.3f}"
                             for p in trace))

    for title, group in (("非足接触", nonfoot), ("驶离赛道", lane)):
        observed = [r for r in group if r.get("failure_pose_trace")]
        traces = [r["failure_pose_trace"] for r in observed]
        if not traces:
            continue
        end = [trace[-1] for trace in traces]
        print(f"{title}终止位姿覆盖 {len(end)}/{len(group)} 局  "
              f"终止 X 均值 m {avg(p['base_x_m'] for p in end)}  "
              f"最大 X 均值 m {avg(r.get('audit_peak_x_m') for r in observed)}")
        if group is lane:
            print(f"越界方向 +Y / -Y  {sum(p['base_y_m'] > 0 for p in end)} / "
                  f"{sum(p['base_y_m'] < 0 for p in end)}  横向速度绝对值均值 m/s {avg(abs(p['vy_m_s']) for p in end)}")
        paired = [t for t in traces if len(t) > 1]
        if paired:
            print(f"{title}姿态配对 {len(paired)} 局  最早快照至终止平均间隔 s "
                  f"{avg(t[-1]['time_s'] - t[0]['time_s'] for t in paired)}  各项均值（前 → 终止）")
            for name, key in (("倾角 °", "tilt_deg"), ("离地高度 m", "height_m")):
                print(f"{name}  {avg(t[0][key] for t in paired)} → {avg(t[-1][key] for t in paired)}")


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


def park_report(rows):
    """Audit the gate that was active on each action, without replay."""
    by_gain = defaultdict(list)
    for row in rows:
        by_gain[row.get("odo_episode_gain")].append(row)
    for gain, group in by_gain.items():
        if gain is not None or len(by_gain) > 1:
            print(f"Park · 本局里程计增益 {gain if gain is not None else '未记录'}")
        _park_report_group(group)


def _approach_report(data):
    """Allow old Park logs to explain a low arrival rate even with no captures."""
    distances = [r["min_distance_m"] for r in data]
    print(f"真值最近距离 ≤40 cm {sum(d <= .40 for d in distances)}/{len(data)}"
          f"  ≤25 cm {sum(d <= .25 for d in distances)}/{len(data)}"
          f"  到达 {sum(r['reached'] for r in data)}/{len(data)}"
          f"  最近距离均值 {fmean(distances):.3f} m")
    if all(r.get("distance_m") is not None for r in data):
        final = fmean(r["distance_m"] for r in data)
        print(f"结束距离均值 {final:.3f} m  结束比最近远 {final - fmean(distances):+.3f} m")

    if offsets := offset_summary(data):
        print(offsets)
    if summary := miss_summary(data):
        print(summary)


def offset_summary(data):
    """Do not subtract independent minima or treat waypoint noise as odometry."""
    fields = ("min_distance_m", "park_est_at_closest_m",
              "park_odom_along_at_closest_m", "park_goal_bias_along_m")
    pairs = [tuple(row[k] for k in fields) for row in data
             if all(isinstance(row.get(k), (float, int)) and math.isfinite(row[k]) for k in fields)]
    if not pairs:
        return None
    errors = [estimate - distance for distance, estimate, _, _ in pairs]
    return (f"真值最近点同拍 {len(pairs)}/{len(data)} 局  估计减真值 {fmean(errors):+.4f} m"
            f"  绝对误差 {fmean(map(abs, errors)):.4f} m"
            f"  纵向里程偏差 {fmean(p[2] for p in pairs):+.4f} m（正值为多估）"
            f"  纵向指令偏置 {fmean(p[3] for p in pairs):+.4f} m（正值为目标更远）")


def miss_summary(data):
    # Describe the closest point of each miss. This is one snapshot per
    # episode, not an estimate of where the controller first requested stop.
    misses = [r for r in data if not r["reached"]]
    offsets = []
    for row in misses:
        snap = row.get("closest") or {}
        if (snap.get("base_x_m") is None or snap.get("base_y_m") is None
                or row.get("goal_y_m") is None):
            continue
        x, y = row["goal_x_m"], row["goal_y_m"]
        length = math.hypot(x, y)
        if not length:
            continue
        dx, dy = x - snap["base_x_m"], y - snap["base_y_m"]
        offsets.append(((dx * x + dy * y) / length, abs(dy * x - dx * y) / length))
    if offsets:
        return (f"未到达局最近点 {len(offsets)}/{len(misses)}  沿目标方向剩余中位数"
              f" {median(d for d, _ in offsets):+.3f} m（负值表示越过）"
              f"  绝对侧偏中位数 {median(d for _, d in offsets):.3f} m")


def _park_report_group(rows):
    for phase, drill in (("brake", False), ("brake", True), ("full", False)):
        data = [r for r in rows if r.get("park_phase") == phase and bool(r.get("park_drill")) == drill]
        if not data:
            continue
        pose = [r for r in data if r["pose_ticks"] > 0]
        frames = sum(r["pose_ticks"] for r in data)
        locked = frames - sum(r["moving_in_pose_ticks"] for r in data)
        group = "drill（不计验收）" if drill else phase
        print(f"Park {group}  {len(data)} 局  到达 {sum(r['reached'] for r in data)}"
              f"  位姿达标 {len(pose)}  站稳 {sum(r['settled'] for r in data)}")
        _approach_report(data)
        if phase == "brake" and not drill:
            bins = defaultdict(list)
            for r in data:
                x = r["goal_x_m"]
                bins[0 if x < 1.0 else 1 if x < 1.3 else 2].append(r)
            for i, label in enumerate(("X < 1.0", "1.0 ≤ X < 1.3", "X ≥ 1.3")):
                if group := bins[i]:
                    print(f"  {label} m  到达 {sum(r['reached'] for r in group)}/{len(group)}"
                          f"  位姿达标 {sum(r['pose_ticks'] > 0 for r in group)}"
                          f"  最近距离中位数 {median(r['min_distance_m'] for r in group):.3f} m")
        if not pose:
            continue
        print(f"位姿达标帧中已锁停 {locked}/{frames}  "
              f"达标局平均累计在区 {0.02 * frames / len(pose):.3f} s  "
              f"达标局平均最长连续停稳 {fmean(r['longest_hold_s'] for r in pose):.3f} s")
        if all("park_pose_counts" in r for r in pose):
            c = totals(pose, "park_pose_counts")
            print(f"全部达标帧 · 动作前未锁停  仅距离 {c['lock_distance_ticks']}"
                  f"  仅航向 {c['lock_yaw_ticks']}  两项均超 {c['lock_both_ticks']}"
                  f"  均合格仍未锁停（异常） {c['lock_anomaly_ticks']}")
            print(f"全部达标帧 · 动作后真值  仅线速度超限 {c['speed_ticks']}"
                  f"  仅偏航角速度超限 {c['yaw_rate_ticks']}  两项均超 {c['speed_both_ticks']}"
                  f"  两项均合格 {c['stopped_ticks']}")
            print(f"连续停稳中断 {sum(r['hold_breaks'] for r in pose)} 次")
        print("连续停稳中断原因（可重叠）", totals(pose, "hold_break_causes"))
        for key, name in (("first_capture", "首次位姿达标"), ("closest", "最近点且位姿达标")):
            samples = []
            for r in pose:
                s = r.get(key)
                if not s or s.get("actor_pre_distance_m") is None or s.get("actor_pre_yaw_rad") is None:
                    continue
                if key == "closest" and (
                    s["distance_m"] > r["position_tolerance_m"]
                    or abs(s["heading_rad"]) > r["yaw_tolerance_rad"]
                    or (r["reason"] == "failure" and abs(s["remaining_s"] - (r["budget_s"] - r["duration_s"])) < 1e-5)
                ):
                    continue
                samples.append((r, s))
            if not samples:
                print(f"{name}  无可用快照")
                continue
            # The action was selected one tick before the post-step truth.
            # Prefer exact device comparisons. Legacy snapshots only have floats.
            gates, motion = Counter(), Counter()
            inner = mismatch = late = 0
            for r, s in samples:
                scale = r.get("park_entry_scale", 0.70)
                d, yaw = scale * r["position_tolerance_m"], scale * r["yaw_tolerance_rad"]
                if s["moving"]:
                    distance_ok = s.get("actor_pre_distance_ok", s["actor_pre_distance_m"] <= d)
                    yaw_ok = s.get("actor_pre_yaw_ok", abs(s["actor_pre_yaw_rad"]) <= yaw)
                    gates[not distance_ok, not yaw_ok] += 1
                motion[s["speed_m_s"] >= 0.15, abs(s["yaw_rate_rad_s"]) >= 0.30] += 1
                if s["distance_m"] <= d and abs(s["heading_rad"]) <= yaw:
                    inner += 1
                    mismatch += int(s["moving"])
                late += s["remaining_s"] + 1e-6 < (r["hold_required_ticks"] - 1) * 0.02
            ring = "锁停范围" if any(r.get("park_entry_scale") == 1 for r, _ in samples) else "内圈"
            print(f"{name}  快照 {len(samples)}/{len(pose)}  已锁停 {len(samples) - gates.total()}"
                  f"  剩余时间不足 {late}  动作后真值进入{ring} {inner}，其中本拍未锁停 {mismatch}")
            print(f"  动作前估计未锁停 {gates.total()}  仅距离 {gates[True, False]}"
                  f"  仅航向 {gates[False, True]}  两项均超 {gates[True, True]}  两项均在{ring} {gates[False, False]}")
            print(f"  动作后真值  仅线速度超限 {motion[True, False]}  仅偏航角速度超限 {motion[False, True]}"
                  f"  两项均超 {motion[True, True]}  两项均合格 {motion[False, False]}")
        print("每组每局至多一帧，两组可重复。动作前后相差一拍，锁停差异不能直接归因于里程计。")


def report(rows, metrics=()):
    if metrics:
        if any(m.get("mixed_course") == 1 for m in metrics):
            print("混合课程的样本和耗时覆盖全部环境，下列回合指标仅统计玩具。")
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
    park_report(rows)
    contact_report(rows)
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
            "移动标记为真（Park 表示未锁停）",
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
            "位姿达标拍数 / 移动标记为真（Park 表示未锁停） / 碰撞失格",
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


def knee_report(rows):
    from scripts.knee_report import compare

    # Reuse immutable scene / command fields only. No outcome from the longer
    # B trajectory belongs to the earlier strict stop.
    original = []
    for row in rows:
        if "knee_recovery" not in row:
            raise ValueError("Missing knee trial telemetry")
        cutoff = row.get("knee_baseline")
        if (cutoff is None) != (row["knee_recovery"] is None):
            raise ValueError("Missing or stale shadow cutoff")
        if cutoff is None:
            original.append(row)
        else:
            keys = ("env", "goal", "iteration", "scene", "layout_variant", "layout_dx_m", "layout_dy_m")
            original.append({**{k: row[k] for k in keys if k in row}, **cutoff})
    return compare(original, rows)


def probe(checkpoint, args):
    """Run an independent, deterministic-actor evaluation. No training logs or output files."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from long_t1.isaac.evaluate import evaluate

    def show(rows):
        if rows:
            print(f"存档轮次 {rows[0]['iteration']}  评估种子 {args.seed}")
        if args.knee_ab:
            return knee_report(rows)
        report(rows)

    gain = "采用存档主增益" if args.odom_gain is None else f"指定 GRU 增益 {args.odom_gain:g}"
    old = os.environ.get("LONG_CONTACT_PAIRS")
    try:
        os.environ["LONG_CONTACT_PAIRS"] = "1"
        print(f"独立评估  {checkpoint}  {args.scene}  {args.probe} 局  "
              f"布局种子 {args.layout_seed}  DR {args.dr_mode}  {gain}")
        summary = evaluate(
            checkpoint, scene=args.scene, episodes=args.probe, device=args.device,
            seed=args.seed, layout_seed=args.layout_seed, dr_mode=args.dr_mode,
            episode_report=show, knee_ab=args.knee_ab,
            expected_iteration=args.expect_iteration, odom_gain=args.odom_gain,
        )
        if args.knee_ab:
            print("B 实际 GRU 增益", summary.get("odom_gain", "无 GRU"), "  放行局数", summary["knee_releases"])
        else:
            print("评估汇总", json.dumps(summary, ensure_ascii=False, allow_nan=False))
    finally:
        if old is None:
            os.environ.pop("LONG_CONTACT_PAIRS", None)
        else:
            os.environ["LONG_CONTACT_PAIRS"] = old


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path, help="toy run directories or evaluation JSON files")
    window_args = p.add_mutually_exclusive_group()
    window_args.add_argument("--samples", type=int)
    window_args.add_argument("--park-window", type=int, metavar="N",
                             help="Read N completed Park-v3, Park-v4 or Park-v5 iterations, printing only parking diagnostics")
    window_args.add_argument("--stage", choices=("walk", "brake", "full", "toys"))
    p.add_argument("--recent-episodes", type=int, help="Last N episodes of --stage (default 1024)")
    p.add_argument("--end", type=int, help="last training iteration, inclusive")
    window_args.add_argument("--probe", type=int, metavar="N", help="Evaluate one .pt on N Isaac Lab worlds with direct Newton partner IDs")
    p.add_argument("--scene", default="toy_l0_4", help="Fixed scene for --probe")
    p.add_argument("--device", default="cuda:0", help="Device for --probe")
    p.add_argument("--dr-mode", choices=("checkpoint", "clean", "full"), default="checkpoint")
    p.add_argument("--layout-seed", type=int, default=2026)
    p.add_argument("--seed", type=int, default=3029)
    p.add_argument("--knee-ab", action="store_true", help="Pair V17 strict stop with upright knee recovery in one --probe")
    p.add_argument("--expect-iteration", type=int, help="Reject a changed checkpoint before launching Isaac Lab")
    p.add_argument("--odom-gain", type=float, help="Override stored GRU gain for this --probe only")
    args = p.parse_args()
    if args.probe is None and (args.knee_ab or args.expect_iteration is not None or args.odom_gain is not None):
        p.error("--knee-ab, --expect-iteration and --odom-gain require --probe")
    if args.probe is not None:
        if args.probe < 1 or len(args.runs) != 1 or args.runs[0].suffix != ".pt":
            p.error("--probe requires a positive count and one .pt checkpoint")
        if args.end is not None or args.recent_episodes is not None:
            p.error("Log window options do not apply to --probe")
        return probe(args.runs[0], args)
    if args.recent_episodes is not None and (not args.stage or args.recent_episodes < 1):
        p.error("--recent-episodes requires --stage and a positive count")
    for path in args.runs:
        print(f"\n【{path}】")
        if args.park_window is not None:
            if not path.is_dir() or args.park_window < 1:
                p.error("--park-window expects a training directory and a positive count")
            metrics, rows = window(path, None, args.end, iterations=args.park_window, include_drills=True)
            reward = metrics[0].get("park_reward")
            if reward not in ("park-v3", "park-v4", "park-v5") or not all(
                m.get("park_reward") == reward and m.get("park_phase") for m in metrics
            ):
                p.error("Expected Park-v3, Park-v4 or Park-v5 logs with park_phase, select a window within one run")
            if reward in ("park-v4", "park-v5"):
                for row in rows:
                    row.setdefault("park_entry_scale", 1.0)
            print(f"轮次 {metrics[-1]['iteration']}–{metrics[0]['iteration']}  "
                  f"排除跨阶段旧回合 {sum(m.get('park_excluded_episodes', 0) for m in metrics)}")
            drills = sum(m.get("park_drill_episodes", 0) for m in metrics)
            if drills:
                settled = sum(m.get("park_drill_settled", 0) for m in metrics)
                print(f"另有近距练习 {drills} 局，站稳 {settled} 局，均不计入验收")
            if not any(r["park_phase"] in ("brake", "full") for r in rows):
                print("当前窗口没有短停或全程的结算回合。")
            park_report(rows)
        elif args.stage:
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
