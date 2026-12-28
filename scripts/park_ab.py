"""Run a paired 2×2 Park brake evaluation, one fresh Isaac Lab process per arm."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .park_identity import identity_lines, snapshot_sha256
else:
    from park_identity import identity_lines, snapshot_sha256

ARMS = (
    ("v3", 0, "原控制+解析"),
    ("v4", 0, "新控制+解析"),
    ("v3", 1, "原控制+FMN"),
    ("v4", 1, "新控制+FMN"),
)


def _paired(arms, episodes):
    reference = None
    rows = []
    for (version, gain, _), result in zip(ARMS, arms, strict=True):
        summary = result["summary"]
        group = sorted(result["episodes"], key=lambda r: r["env"])
        if (
            summary["park_ab"] != version
            or summary["odom_gain"] != gain
            or result["scene"] != "toy_empty_full"
            or [r["env"] for r in group] != list(range(episodes))
        ):
            raise ValueError(
                "Inconsistent controller or incomplete first-episode lane set"
            )
        for row in group:
            if (
                row["park_phase"] != "brake"
                or row["budget_s"] != 14
                or row["hold_required_ticks"] != 100
                # Older evaluators emitted only the arm-wide runtime gain.
                or row.get("odo_episode_gain", summary["odom_gain"]) != gain
                or row["park_entry_scale"] != (1.0 if version == "v4" else 0.70)
                or not 0.64999 <= row["goal_x_m"] <= 1.65001
                or not 0 <= row["moving_in_pose_ticks"] <= row["pose_ticks"]
            ):
                raise ValueError(f"Invalid Brake result in lane {row['env']}")
        signature = (
            result["iteration"],
            result["seed"],
            result["initial_phase"],
            result["isaac"]["evaluation_dr"],
            summary["park_initial_sha256"],
            [(r["goal_x_m"], r["goal_y_m"], r["goal_yaw_rad"]) for r in group],
        )
        if reference is not None and signature != reference:
            raise ValueError(
                "Unpaired initial state, lane targets or checkpoint. No comparison."
            )
        reference = signature
        rows.append(group)
    return rows


def _fraction(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "—"


def report(arms, episodes, *, checkpoint_sha256=None):
    rows = _paired(arms, episodes)
    base = arms[0]
    lines = [
        (
            f"Park Brake · 第 {base['iteration']} 轮 · seed {base['seed']} · 每组 {episodes} 局 · "
            f"DR {base['isaac']['evaluation_dr']} · 已核对各 lane 初始状态与目标"
        ),
        "锁停率按位置与航向均达标帧加权。站稳要求连续 2 s。每条 lane 只取首局。",
        "组别\t到达\t达标帧锁停\t站稳\t失败\t超时\t平均最长停稳(s)\t终点里程误差(m)",
    ]
    if base["summary"]["precision_smoke"]:
        lines.insert(0, "仅为 smoke 联调，不能用于正式验收。")
    if base["isaac"]["evaluation_dr"] != "clean":
        lines.insert(
            1,
            "初始配对后不同终止时刻可能改变随机扰动序列。隔离控制差异请用 --dr-mode clean。",
        )
    for (_, _, label), group in zip(ARMS, rows, strict=True):
        pose = sum(r["pose_ticks"] for r in group)
        locked = pose - sum(r["moving_in_pose_ticks"] for r in group)
        lines.append(
            "\t".join(
                [
                    label,
                    _fraction(sum(r["reached"] for r in group), episodes),
                    _fraction(locked, pose),
                    _fraction(sum(r["settled"] for r in group), episodes),
                    _fraction(sum(r["reason"] == "failure" for r in group), episodes),
                    _fraction(sum(r["reason"] == "timeout" for r in group), episodes),
                    f"{sum(r['longest_hold_s'] for r in group) / episodes:.3f}",
                    f"{sum(r['odom_error_m'] for r in group) / episodes:.4f}",
                ]
            )
        )
    for before, after in ((0, 1), (2, 3), (0, 2), (1, 3)):
        delta = [
            int(b["settled"]) - int(a["settled"])
            for a, b in zip(rows[before], rows[after], strict=True)
        ]
        lines.append(
            f"{ARMS[before][2]} → {ARMS[after][2]}　同 lane 新增站稳 {delta.count(1)} 局，"
            f"失去站稳 {delta.count(-1)} 局，净变化 {100 * sum(delta) / episodes:+.1f} 个百分点"
        )
    lines.extend(identity_lines(arms, [arm[2] for arm in ARMS], rows, checkpoint_sha256))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3029)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dr-mode", choices=("clean", "checkpoint"), default="checkpoint"
    )
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    results = []
    with tempfile.TemporaryDirectory(prefix="long-park-") as tmp:
        # The trainer can replace latest.pt between launches. Pin its bytes once.
        snapshot = Path(tmp) / "snapshot.pt"
        shutil.copyfile(args.checkpoint, snapshot)
        digest = snapshot_sha256(snapshot)
        for version, gain, label in ARMS:
            print(f"评估 {label}", file=sys.stderr, flush=True)
            output = Path(tmp) / f"{version}-{gain}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "long_t1.isaac.evaluate",
                    "--checkpoint",
                    str(snapshot),
                    "--scene",
                    "toy_empty_full",
                    "--park-ab",
                    version,
                    "--odom-gain",
                    str(gain),
                    "--episodes",
                    str(args.episodes),
                    "--seed",
                    str(args.seed),
                    "--device",
                    args.device,
                    "--dr-mode",
                    args.dr_mode,
                    "--output",
                    str(output),
                ],
                check=True,
                stdout=sys.stderr,
            )
            results.append(json.loads(output.read_text(encoding="utf-8")))
    print(report(results, args.episodes, checkpoint_sha256=digest))


if __name__ == "__main__":
    main()
