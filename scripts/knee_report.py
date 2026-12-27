"""V18 paired first-episode report. A is the original stop on B's trajectory."""

from collections import Counter, defaultdict
from math import isclose
from statistics import median

_KNEES = {f"{leg}_KNEE_Link" for leg in ("FL", "FR", "RL", "RR")}
_BLOCK = {
    "other_failure": "同时触发其他失败",
    "floor": "非足触地",
    "base": "机身撞击",
    "other_link": "其他刚体",
    "unconfirmed": "对象未确认",
    "posture": "姿态未达标",
    "strict_toy": "严格碰撞终止",
    "ineligible_scene": "场景不适用",
}


def _knee(event):
    return (
        event.get("rule") == "hard_residual"
        and event.get("object") == "toy"
        and event.get("link") in _KNEES
    )


def _same_event(event, first):
    """Check the first allowed link and physical substep, including ties."""
    return (
        _knee(first)
        and event["link"] == first["link"]
        and isclose(event["time_s"], first["time_s"], abs_tol=1e-6)
        and all(
            event.get(k) == first.get(k) for k in ("tick", "substep", "partner_path")
        )
    )


def _mismatch(a, b):
    for field in ("scene", "iteration", "goal"):
        if a.get(field) is None or a[field] != b.get(field):
            return field
    # Fixed, non-random scenes have no layout fields in either row.
    layout = ("layout_variant", "layout_dx_m", "layout_dy_m")
    if any(k in a or k in b for k in layout):
        for k in layout:
            if a.get(k) is None or a[k] != b.get(k):
                return k
    return None


def _group(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("env")].append(row)
    return grouped


def _counts(counts):
    return "、".join(f"{key} {n}" for key, n in counts.items()) or "无"


def _outcomes(rows):
    return {
        **{
            k: sum(row["reason"] == k for row in rows)
            for k in ("failure", "timeout", "success")
        },
        **{k: sum(row[k] for row in rows) for k in ("reached", "settled")},
    }


def _recovery(rows):
    """One observation per released episode even when several knees hit together."""
    rec = [row["knee_recovery"] for row in rows]
    counts = {
        key: sum(r[key] for r in rec) for key in ("recovered", "advanced", "sustained")
    }
    counts.update(
        both=sum(r["recovered"] and r["advanced"] for r in rec),
        repeated=sum(r["bouts"] >= 2 for r in rec),
        short=sum(r["observed_s"] < 2.0 - 1e-6 and not r["recovered"] for r in rec),
    )
    recovered = [r["recovery_s"] for r in rec if r["recovered"]]
    causes = Counter()
    sides = Counter()
    legs = defaultdict(Counter)
    for row, r in zip(rows, rec, strict=True):
        leg = legs[r["first"]["link"]]
        leg["episodes"] += 1
        for key in ("recovered", "advanced", "sustained"):
            leg[key] += r[key]
        tags = set(row["failure_causes"])
        causes.update(sorted(tags))
        if "lane_exit" in tags:
            trace = row.get("failure_pose_trace") or []
            y = trace[-1]["base_y_m"] if trace else None
            side = "+Y" if y and y > 0 else "-Y" if y and y < 0 else "未知"
            sides[side] += 1
            leg[side] += 1

    def med(key):
        return median(r[key] for r in rec)

    print(
        f"放行后  {len(rows)} 局  2 s 内恢复 {counts['recovered']}  "
        f"前进至少 0.30 m {counts['advanced']}  两项均满足 {counts['both']}"
    )
    delay = f"{median(recovered):.3f}" if recovered else "—"
    print(
        f"恢复用时中位 s {delay}  未恢复且观察不足 2 s {counts['short']}  "
        f"最大 / 终局 ΔX 中位 m {med('max_dx_m'):.3f} / {med('end_dx_m'):.3f}"
    )
    print(
        f"持续顶撞 {counts['sustained']}  多次碰撞 {counts['repeated']}  "
        f"最长连续顶撞 s {max(r['longest_push_s'] for r in rec):.3f}  "
        f"膝撞峰值中位 / 最大 N {med('peak_n'):.1f} / {max(r['peak_n'] for r in rec):.1f}  "
        f"额外惩罚中位 {med('cost'):.3f}"
    )
    print(f"后续失败标签（可重叠）  {_counts(causes)}  越界方向 {_counts(sides)}")
    print("首次放行刚体  局数  恢复 / 前进 / 持续顶撞  越界 +Y / -Y")
    for link, leg in sorted(legs.items()):
        print(
            f"{link}  {leg['episodes']}  {leg['recovered']} / {leg['advanced']} / "
            f"{leg['sustained']}  {leg['+Y']} / {leg['-Y']}"
        )
    print(
        "恢复要求连续 0.30 s 姿态稳定并脱离全部玩具。持续顶撞为连续膝碰玩具至少 0.20 s。"
    )
    return {**counts, "causes": dict(causes), "lane": dict(sides)}


def compare(baseline, treatment):
    """Compare per-env first episodes without treating unmatched events as releases."""
    left, right = _group(baseline), _group(treatment)
    matched = []
    shapes = defaultdict(Counter)
    continued = []
    excluded, blocked = Counter(), Counter()
    confirmed = 0
    for env in left.keys() | right.keys():
        if env is None or not left[env] or not right[env]:
            excluded["缺少环境或单侧记录"] += 1
            continue
        if len(left[env]) != 1 or len(right[env]) != 1:
            excluded["环境重复"] += 1
            continue
        a, b = left[env][0], right[env][0]
        mismatch = _mismatch(a, b)
        if mismatch:
            excluded[mismatch] += 1
            continue
        knees = [e for e in a["nonfoot_triggers"] if _knee(e)]
        trial = b.get("knee_recovery")
        if trial is not None:
            if not any(_same_event(e, trial["first"]) for e in knees):
                excluded["首次膝撞不一致"] += 1
                continue
            continued.append(b)
        elif b.get("knee_blocked") or knees:
            cause = b.get("knee_blocked") or "原因缺失"
            blocked[cause] += 1
        confirmed += bool(knees)
        if knees:
            first = min(knees, key=lambda e: e["time_s"])
            key = first.get("robot_shape_path", "未确认自身形状").rsplit("/", 1)[-1]
            stats = shapes[key]
            stats["episodes"] += 1
            if "same_leg_foot_contact" in first:
                stats["measured"] += 1
                stats["foot_quiet"] += not first["same_leg_foot_contact"]
            onset = a.get("first_toy_contact")
            if onset is not None and "tick" in onset and "tick" in first:
                stats["timed"] += 1
                stats["earlier"] += onset["tick"] < first["tick"]
        matched.append((a, b))

    print(
        "V18 同轨迹配对  A 在原规则首次终止时截断，B 在允许时继续，未放行的回合两侧均保留。"
    )
    print(
        f"输入 A / B {len(baseline)} / {len(treatment)}  配对 {len(matched)}  "
        f"排除 {_counts(excluded)}"
    )
    print(
        f"A 确认膝撞玩具 {confirmed}  放行 {len(continued)}  硬碰撞未放行（含其他刚体） "
        f"{_counts({_BLOCK.get(k, k): v for k, v in blocked.items()})}"
    )
    result = {
        "paired": len(matched),
        "confirmed": confirmed,
        "released": len(continued),
        "excluded": dict(excluded),
        "blocked": dict(blocked),
        "shapes": {k: dict(v) for k, v in shapes.items()},
    }
    if shapes:
        print(
            "A 每局最早确认的膝部硬碰撞  机器人碰撞形状 / 局数 / 同控制步同腿足端残差未超限 / 此前已有玩具接触"
        )
        for name, stats in sorted(shapes.items()):
            print(
                f"  {name}  {stats['episodes']}  {stats['foot_quiet']}/{stats['measured']}  "
                f"{stats['earlier']}/{stats['timed']}"
            )
    if matched:
        print("回合组  局数  失败 / 超时 / 合格成功  到达 / 站稳")
        for key, label, rows in (
            ("baseline", "A 全部配对", [a for a, _ in matched]),
            ("treatment", "B 全部配对", [b for _, b in matched]),
            ("continued", "B 仅放行", continued),
        ):
            if rows:
                c = result[key] = _outcomes(rows)
                print(
                    f"{label}  {len(rows)}  {c['failure']} / {c['timeout']} / {c['success']}  "
                    f"{c['reached']} / {c['settled']}"
                )
    if continued:
        result["recovery"] = _recovery(continued)
    return result
