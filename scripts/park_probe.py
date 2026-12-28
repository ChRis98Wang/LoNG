"""Compare Park mean vs sampled actions under clean and checkpoint randomization."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import fmean

if __package__:
    from .audit_toy import miss_summary, offset_summary
    from .park_identity import identity_lines, snapshot_sha256
else:
    from audit_toy import miss_summary, offset_summary
    from park_identity import identity_lines, snapshot_sha256

ARMS = (
    ("clean", "mean"),
    ("clean", "sample"),
    ("checkpoint", "mean"),
    ("checkpoint", "sample"),
)
LABELS = tuple(f"{dr}/{mode}" for dr, mode in ARMS)


def _paired(arms, episodes):
    """Require the same target per lane across DR and the same reset within DR."""
    rows = []
    reference = None
    initial = {}
    for (dr, mode), arm in zip(ARMS, arms, strict=True):
        summary = arm["summary"]
        version, gain = summary["park_ab"], summary["odom_gain"]
        group = sorted(arm["episodes"], key=lambda row: row["env"])
        if (
            arm["scene"] != "toy_empty_full"
            or arm["isaac"]["evaluation_dr"] != dr
            or summary["park_probe"] != mode
            or version not in ("v3", "v4", "v5")
            or gain not in (0, 1)
            or [row["env"] for row in group] != list(range(episodes))
        ):
            raise ValueError(
                f"Unexpected probe configuration or incomplete lanes in {dr}/{mode}"
            )
        digest = summary["park_initial_sha256"]
        if not digest or initial.setdefault(dr, digest) != digest:
            raise ValueError(f"Unpaired initial state within {dr}")
        for row in group:
            if (
                row["park_phase"] != "brake"
                or row["budget_s"] != 14
                or row["hold_required_ticks"] != 100
                or row["position_tolerance_m"] != 0.14
                or row["yaw_tolerance_rad"] != 0.1
                or row.get("odo_episode_gain", gain) != gain
                or row["park_entry_scale"] != (0.70 if version == "v3" else 1.0)
                or not 0.64999 <= row["goal_x_m"] <= 1.65001
                or not 0 <= row["lock_outside_ticks"] <= row["lock_ticks"]
                or (row["first_lock_true_m"] is None) != (row["lock_ticks"] == 0)
                or (
                    row["last_2s_progress_m"] is not None and row["reason"] != "timeout"
                )
            ):
                raise ValueError(
                    f"Invalid Brake result in {dr}/{mode}, lane {row['env']}"
                )
        signature = (
            arm["iteration"],
            arm["seed"],
            arm["initial_phase"],
            version,
            gain,
            summary["precision_smoke"],
            [(r["goal_x_m"], r["goal_y_m"], r["goal_yaw_rad"]) for r in group],
        )
        if reference is not None and reference != signature:
            raise ValueError("Unpaired checkpoint, controller, seed or lane targets")
        reference = signature
        rows.append(group)
    return rows


def _fraction(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "—"


def report(arms, episodes, *, checkpoint_sha256=None):
    rows = _paired(arms, episodes)
    base = arms[0]
    summary = base["summary"]
    lines = [
        (
            f"Park Brake · 第 {base['iteration']} 轮 · seed {base['seed']} · 每组 {episodes} 局 · "
            f"控制 {summary['park_ab']} · 里程计增益 {summary['odom_gain']}"
        ),
        "每个环境只取首局。同一 DR 内初始状态一致，跨 DR 仅配对目标。后续随机扰动可能不同。",
        "40 cm 统计同拍动作前的真值与估计。25 cm 真值和到达用环境动作后记录。估计进圈只看距离。",
        "组别\t真值进40cm\t估计进40cm\t真值进25cm\t估计进25cm\t到达\t估计进14cm\t位置及航向达标\t站稳2s\t失败\t超时",
    ]
    if summary["precision_smoke"]:
        lines.insert(0, "仅为 smoke 联调，不能用于正式验收。")
    for label, group in zip(LABELS, rows, strict=True):
        counts = (
            sum(r["true_brake_ticks"] > 0 for r in group),
            sum(r["est_brake_ticks"] > 0 for r in group),
            sum(r["min_distance_m"] <= 0.25 for r in group),
            sum(r["estimated_min_m"] <= 0.25 for r in group),
            sum(r["reached"] for r in group),
            sum(r["estimated_min_m"] <= 0.14 for r in group),
            sum(r["pose_ticks"] > 0 for r in group),
            sum(r["settled"] for r in group),
            sum(r["reason"] == "failure" for r in group),
            sum(r["reason"] == "timeout" for r in group),
        )
        lines.append("\t".join([label, *(_fraction(n, episodes) for n in counts)]))
    lines += [
        "逐局均值。末2s净靠近仅统计完整超时局，正值表示靠近。圈外锁停按锁停同帧真值距离 >14cm 统计。",
        "组别\t真值最近(m)\t估计最近(m)\t真值终点(m)\t末2s净靠近(m)/局数\t最长停稳(s)\t锁停局/全部局\t首次锁停真距(m)\t圈外锁停局/全部局\t圈外锁停帧/锁停帧",
    ]
    for label, group in zip(LABELS, rows, strict=True):
        progress = [
            r["last_2s_progress_m"]
            for r in group
            if r["last_2s_progress_m"] is not None
        ]
        first = [
            r["first_lock_true_m"] for r in group if r["first_lock_true_m"] is not None
        ]
        lines.append(
            "\t".join(
                [
                    label,
                    f"{fmean(r['min_distance_m'] for r in group):.3f}",
                    f"{fmean(r['estimated_min_m'] for r in group):.3f}",
                    f"{fmean(r['distance_m'] for r in group):.3f}",
                    f"{fmean(progress):+.3f}/{len(progress)}" if progress else "—",
                    f"{fmean(r['longest_hold_s'] for r in group):.3f}",
                    _fraction(len(first), episodes),
                    f"{fmean(first):.3f}" if first else "—",
                    _fraction(
                        sum(r["lock_outside_ticks"] > 0 for r in group), episodes
                    ),
                    _fraction(
                        sum(r["lock_outside_ticks"] for r in group),
                        sum(r["lock_ticks"] for r in group),
                    ),
                ]
            )
        )
    for label, group in zip(LABELS, rows, strict=True):
        if offsets := offset_summary(group):
            lines.append(f"{label}　{offsets}")
        if detail := miss_summary(group):
            lines.append(f"{label}　{detail}")
    for before, after in ((0, 1), (2, 3), (0, 2), (1, 3)):
        delta = [
            int(b["reached"]) - int(a["reached"])
            for a, b in zip(rows[before], rows[after], strict=True)
        ]
        lines.append(
            f"{LABELS[before]} → {LABELS[after]}　新增到达 {delta.count(1)} 局，"
            f"失去到达 {delta.count(-1)} 局，净变化 {100 * sum(delta) / episodes:+.1f} 个百分点"
        )
    lines.extend(identity_lines(arms, LABELS, rows, checkpoint_sha256))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-iteration", type=int, help="Check the weight step, not the log tail")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3029)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    results = []
    with tempfile.TemporaryDirectory(prefix="long-park-probe-") as tmp:
        # Pin latest.pt once, even if the trainer changes it between subprocesses.
        snapshot = Path(tmp) / "snapshot.pt"
        shutil.copyfile(args.checkpoint, snapshot)
        digest = snapshot_sha256(snapshot)
        goals = Path(tmp) / "clean-mean.json"
        for dr, mode in ARMS:
            print(f"评估 {dr}/{mode}", file=sys.stderr, flush=True)
            output = Path(tmp) / f"{dr}-{mode}.json"
            command = [
                sys.executable,
                "-m",
                "long_t1.isaac.evaluate",
                "--scene",
                "toy_empty_full",
                "--dr-mode",
                dr,
                "--park-probe",
                mode,
                "--episodes",
                str(args.episodes),
                "--checkpoint",
                str(snapshot),
                "--output",
                str(output),
                "--device",
                args.device,
                "--seed",
                str(args.seed),
            ]
            if args.expected_iteration is not None:
                command.extend(["--expected-iteration", str(args.expected_iteration)])
            if results:
                command.extend(["--park-goals", str(goals)])
            subprocess.run(command, check=True, stdout=sys.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            if result["seed"] != args.seed:
                raise ValueError("Unexpected probe seed")
            results.append(result)
    print(report(results, args.episodes, checkpoint_sha256=digest))


if __name__ == "__main__":
    main()
