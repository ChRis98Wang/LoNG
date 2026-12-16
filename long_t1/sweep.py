"""Compare phase parameters for one frozen checkpoint on matched episodes."""

import argparse
import csv
from itertools import product
import math
from pathlib import Path
import shlex

from .terrain import SCENES

_PARAMS = ("frequency_hz", "duty", "hind_shift")
_METRICS = ("success_rate", "failure_rate", "timeout_rate", "mean_distance_m",
            "slip_m_s", "phase_mae", "mean_duration_s")


def rank_key(row):
    # A stationary or fallen robot can have very little slip.
    return (-row["success_rate"], row["failure_rate"], row["slip_m_s"], row["phase_mae"])


def main(argv=None, *, evaluator=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--csv", type=Path, default=Path("runs/phase.csv"))
    p.add_argument("--scene", choices=SCENES, default="flat")
    p.add_argument("--device", default="cpu")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--holdout-seed", type=int, help="Recheck only the winner on fresh episodes")
    p.add_argument("--min-success", type=float, default=0.5, help="Screening threshold in (0,1]")
    p.add_argument("--frequency-hz", type=float, nargs="+", default=[1.55, 1.65, 1.75])
    p.add_argument("--duty", type=float, nargs="+", default=[0.56, 0.60, 0.64])
    p.add_argument("--hind-shift", type=float, nargs="+", default=[-0.02, 0., 0.02])
    a = p.parse_args(argv)
    if a.episodes < 1 or a.seed < 0 or not 0 < a.min_success <= 1:
        p.error("Expected episodes > 0, seed >= 0 and 0 < min-success <= 1")
    if a.holdout_seed is not None and (
        a.holdout_seed < 0 or abs(a.holdout_seed - a.seed) < a.episodes
    ):
        p.error("Use non-overlapping search and holdout seed ranges")
    axes = [list(dict.fromkeys(getattr(a, k))) for k in _PARAMS]
    if (not all(math.isfinite(x) for axis in axes for x in axis)
            or not all(0 < x < 25 for x in a.frequency_hz) or not all(0 < x < 1 for x in a.duty)):
        p.error("Expected finite parameters, 0 < frequency-hz < 25 and 0 < duty < 1")
    checkpoint = Path(a.checkpoint)
    if a.csv.resolve() == checkpoint.resolve() or a.csv.suffix.lower() != ".csv":
        p.error("Choose a separate .csv output path")
    if evaluator is None:
        from .evaluate import evaluate
        evaluator = evaluate
    snapshot = checkpoint.stat()

    def run(split, seed, params):
        metrics = evaluator(a.checkpoint, a.episodes, seed, a.scene, device=a.device, **params)
        current = checkpoint.stat()
        if current.st_ino != snapshot.st_ino or current.st_mtime_ns != snapshot.st_mtime_ns:
            raise RuntimeError("Checkpoint changed during sweep. Use a frozen snapshot.")
        values = {k: float(metrics[k]) for k in _METRICS}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Non-finite evaluation for {params}")
        print(f"{split} {params} success={values['success_rate']:.1%}", flush=True)
        return dict(split=split, checkpoint=a.checkpoint, scene=a.scene, episodes=a.episodes,
                    seed=seed, **params, **values, min_success=a.min_success,
                    meets_min_success=values["success_rate"] >= a.min_success)

    rows = [run("search", a.seed, dict(zip(_PARAMS, x))) for x in product(*axes)]
    rows.sort(key=rank_key)
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        winner = rows[0]
        if not winner["meets_min_success"]:
            print("所有候选均未通过基本到达率筛选。请先检查行走和到达能力，不能根据低滑移选用参数。")
            return
        params = {k: winner[k] for k in _PARAMS}
        if a.holdout_seed is not None:
            holdout = run("holdout", a.holdout_seed, params)
            writer.writerow(holdout)
            if not holdout["meets_min_success"]:
                print("留出复测未通过，不能采用这组参数。")
                return
            print(f"通过本轮仿真筛选 {params}，请另测其他地形。")
        else:
            command = ["python", "-m", "long_t1.evaluate", "--checkpoint", a.checkpoint,
                       "--scene", a.scene, "--device", a.device, "--episodes", str(a.episodes),
                       "--seed", str(a.seed + a.episodes + 1000)]
            for k, v in params.items():
                command.extend(["--" + k.replace("_", "-"), str(v)])
            print("候选仅通过初筛。请使用独立种子复测。\n" + shlex.join(command))


if __name__ == "__main__":
    main()
