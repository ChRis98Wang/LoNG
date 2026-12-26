"""Run independent H=64 probes on one idle GPU. Never promote a probe checkpoint."""

import argparse
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gpu",
        required=True,
        type=int,
        help="physical nvidia-smi index, exclusive use",
    )
    p.add_argument("--resume", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="must not already exist")
    p.add_argument(
        "--envs", type=int, nargs="+", default=[128, 256, 384, 512, 640, 768]
    )
    p.add_argument("--iterations", type=int, default=25, help="includes warmup")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--target-gib", type=float, default=20)
    p.add_argument("--reserve-gib", type=float, default=3)
    p.add_argument(
        "--dry-run", action="store_true", help="print plan only, no GPU or files needed"
    )
    a = p.parse_args(argv)
    if (
        a.gpu < 0
        or not 0 <= a.warmup < a.iterations
        or min(a.epochs, a.minibatches) < 1
    ):
        p.error("invalid gpu, warmup, iterations, epochs or minibatches")
    if not all(math.isfinite(v) and v > 0 for v in (a.lr, a.target_gib, a.reserve_gib)):
        p.error("lr and memory sizes must be positive and finite")
    if a.envs != sorted(set(a.envs)) or any(n < 1 or n % a.minibatches for n in a.envs):
        p.error("envs must increase strictly and divide evenly into minibatches")
    a.out = a.out.absolute()
    return a


def command(a, n):
    return [
        sys.executable,
        "-u",
        "-m",
        "long_t1.isaac.toy_train",
        "--device",
        "cuda:0",
        "--resume",
        str(a.out / "frozen.pt"),
        "--out",
        str(a.out / f"n{n}"),
        "--num-envs",
        str(n),
        "--steps",
        "64",
        "--iterations",
        str(a.iterations),
        "--lr",
        str(a.lr),
        "--minibatches",
        str(a.minibatches),
        "--epochs",
        str(a.epochs),
    ]


def smi(device, query):
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(device),
            "--format=csv,noheader,nounits",
            "--query-" + query,
        ],
        text=True,
        timeout=5,
    ).strip()


def idle_gpu(a):
    uuid, total, used = smi(a.gpu, "gpu=uuid,memory.total,memory.used").split(",")
    limit = min(int(a.target_gib * 1024), int(total) - math.ceil(a.reserve_gib * 1024))
    if smi(uuid, "compute-apps=pid") or int(used) >= limit:
        raise RuntimeError(
            f"GPU {a.gpu} busy or insufficient headroom, refusing to launch"
        )
    return uuid, limit


def forecast(rows, n):
    # A screening estimate only. The monitor also covers startup and warmup.
    if not rows:
        return 0
    last = rows[-1]
    peak = last["board_peak_mib"]
    if len(rows) == 1:
        return math.ceil(peak * n / last["envs"])
    prev = rows[-2]
    slope = max(0, peak - prev["board_peak_mib"]) / (last["envs"] - prev["envs"])
    return math.ceil(peak + slope * (n - last["envs"]))


def failure(log, code):
    msg = log.lower()
    if any(
        s in msg for s in ("out of memory", "outofmemory", "cuda_error_out_of_memory")
    ):
        return "oom"
    if re.search(
        r"\b(epa|nconmax|njmax|contact buffer)\b.*(overflow|exceed|full|out of|too small)",
        msg,
    ):
        return "physics_overflow"
    if code:
        error = (
            msg.rsplit("traceback", 1)[-1]
            if "traceback" in msg
            else msg.strip().split("\n")[-1]
        )
        return (
            "physics_error"
            if any(x in error for x in ("newton", "mjwarp", "mujoco_warp"))
            else "failed"
        )
    return "ok"


def summarize(path, a):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != a.iterations:
        raise RuntimeError(f"Incomplete metrics in {path}")
    kept = rows[a.warmup :]
    seconds = sum(r["collect_s"] + r["update_s"] for r in kept)
    uses = [
        r.get("accepted_samples", r["samples"] * r["optimizer_steps"] / a.minibatches)
        for r in kept
    ]
    accepted = sum(uses)
    unique = sum(min(r["samples"], count) for r, count in zip(kept, uses))
    stats = {
        "samples_per_s": round(sum(r["samples"] for r in kept) / seconds, 1),
        "accepted_samples_per_s": round(accepted / seconds, 1),
        "coverage": unique / sum(r["samples"] for r in kept),
        "covered_samples_per_s": round(unique / seconds, 1),
        "kl_stop_rate": statistics.mean(int(r["kl_stop"]) for r in kept),
        "single_step_rate": statistics.mean(
            int(r["optimizer_steps"] == 1) for r in kept
        ),
        "effective_epochs": accepted / sum(r["samples"] for r in kept),
    }
    for key in (
        "optimizer_steps",
        "first_kl",
        "stop_kl",
        "collect_s",
        "update_s",
        "target_kl",
        "lr",
    ):
        values = [r[key] for r in kept if r.get(key) is not None]
        stats[key] = statistics.mean(values) if values else None
    for key in ("profile_policy_ms", "profile_env_ms", "profile_tof_ms"):
        values = [r[key] for r in kept if r.get(key) is not None]
        stats[key] = statistics.mean(values) if values else None
    for key in ("peak_cuda_mib", "peak_reserved_mib"):
        stats[key] = max((r[key] for r in rows if key in r), default=None)
    return stats


def run_stage(a, n, uuid, limit):
    # The only process we signal is our own child. A sampled limit cannot prevent all OOMs.
    log = a.out / f"n{n}.log"
    peak = 0
    with log.open("x") as stream:
        proc = subprocess.Popen(
            command(a, n),
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
        )
        try:
            while proc.poll() is None:
                peak = max(peak, int(smi(uuid, "gpu=memory.used")))
                if peak >= limit:
                    break
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    status = (
        "memory_limit"
        if peak >= limit
        else failure(log.read_text(errors="replace"), proc.returncode)
    )
    row = {
        "envs": n,
        "board_peak_mib": peak,
        "limit_mib": limit,
        "status": status,
        "returncode": proc.returncode,
    }
    if status == "ok":
        row.update(summarize(a.out / f"n{n}" / "metrics.jsonl", a))
        if max(row["peak_reserved_mib"] or 0, row["peak_cuda_mib"] or 0) >= limit:
            row["status"] = "memory_limit"
    return row


def shortlist(rows):
    """Rank measured settings by fresh samples used per second, not by memory alone."""
    usable = [
        r
        for r in rows
        if r["status"] == "ok"
        and r.get("coverage", 0) >= 0.90
        and r["effective_epochs"] >= 1
        and r["single_step_rate"] <= 0.1
        and r.get("first_kl") is not None
        and r.get("target_kl", 0)
        and r["first_kl"] < r["target_kl"]
    ]
    if not usable:
        return {
            "candidate": None,
            "reason": "check_first_kl_and_learning_rate_or_extend_sweep",
        }
    best = max(usable, key=lambda r: r["covered_samples_per_s"])
    near = [r for r in usable if r["board_peak_mib"] >= r["limit_mib"] * 0.90]
    return {
        "candidate": best["envs"],
        "near_budget": max(near, key=lambda r: r["covered_samples_per_s"])["envs"]
        if near
        else None,
        "reason": "verify_candidate_over_100_iterations_and_evaluate_task_success",
    }


def main(argv=None):
    a = options(argv)
    if a.dry_run:
        print(
            f"GPU {a.gpu} (physical), {a.target_gib} GiB target, {a.reserve_gib} GiB reserve"
        )
        print(f"Snapshot {a.resume} -> {a.out / 'frozen.pt'}")
        for n in a.envs:
            print(shlex.join(command(a, n)))
        return 0
    if not a.resume.is_file():
        raise FileNotFoundError(a.resume)
    uuid, limit = idle_gpu(a)
    a.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(a.resume, a.out / "frozen.pt")
    rows = []
    with (a.out / "summary.jsonl").open("x") as report:
        for n in a.envs:
            estimate = forecast(rows, n)
            if estimate >= limit:
                row = {
                    "envs": n,
                    "status": "predicted_limit",
                    "expected_mib": estimate,
                    "limit_mib": limit,
                }
            else:
                if idle_gpu(a) != (uuid, limit):
                    raise RuntimeError("GPU changed during probes")
                print(
                    f"GPU {a.gpu}, N={n}, sampled limit {limit} MiB. See {a.out}/n{n}.log",
                    flush=True,
                )
                row = run_stage(a, n, uuid, limit)
            line = json.dumps(row, allow_nan=False)
            print(line, file=report, flush=True)
            print(line, flush=True)
            if row["status"] != "ok":
                break
            rows.append(row)
    result = shortlist(rows)
    result.update(
        gpu=a.gpu,
        limit_mib=limit,
        steps=64,
        minibatches=a.minibatches,
        epochs=a.epochs,
        lr=a.lr,
    )
    (a.out / "recommendation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if row["status"] in ("ok", "predicted_limit") else 1


if __name__ == "__main__":
    sys.exit(main())
