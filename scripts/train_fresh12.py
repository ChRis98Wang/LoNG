"""Preview or launch this host's share of the six fresh T1 policies.

Run locally on each training host. Without flags, preview only. Use --monitor
alone to serve the read-only dashboard or --launch to start training.
"""

import argparse
import json
import math
import os
import pickle
import shlex
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "4004": (
        (
            "0",
            "spatial",
            "Clearance-Spatial",
            (
                "--foothold-method clearance --foothold-control spatial "
                "--spatial-ttl-s 8 --rear-clean-min 0.20"
            ),
        ),
        ("2", "risk", "LoNG-Risk", ""),
    ),
    "2101": (
        ("1", "probability", "Probability", "--foothold-method probability"),
        ("3", "clearance", "Clearance", "--foothold-method clearance"),
        ("4", "swing", "Swing", "--foothold-method swing"),
        (
            "5",
            "locked",
            "Clearance-Locked",
            "--foothold-method clearance --foothold-control locked --rear-clean-min 0.20",
        ),
    ),
}


@dataclass(frozen=True)
class Job:
    command: list[str]
    log: Path
    gpu: str | None = None
    output: Path | None = None


def plan(args):
    root = args.root.expanduser().resolve()
    directory = (root / "smoke" if args.smoke else root) / args.host
    common = [
        sys.executable,
        "-u",
        "-m",
        "long_t1.isaac.toy_train",
        "--fresh-course",
        "--train-odom",
        "--odom-gain",
        "0",
        "--device",
        "cuda:0",
        "--num-envs",
        str(args.num_envs),
        "--steps",
        "64",
        "--iterations",
        "50000",
        "--epochs",
        "3",
        "--minibatches",
        "4",
        "--lr",
        "2e-5",
        "--seed",
        "2026",
        "--layout-seed",
        "2026",
    ]
    if args.smoke:
        common.append("--smoke")
    monitor = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "monitor_long.py"),
        "--port",
        str(args.port),
    ]
    for gpu, name, label, flags in JOBS[args.host]:
        out = directory / name
        command = [*common, "--out", str(out), *flags.split()]
        monitor.extend(["--run", gpu, f"{args.host} · {label}", str(out)])
        yield Job(command, out.with_suffix(".log"), gpu, out)
    if args.monitor:
        yield Job(monitor, directory / f"monitor-{args.port}.log")


def verify_smoke(job):
    """Require joint training and a readable GRU checkpoint on every GPU."""
    import torch

    out = job.output
    try:
        metrics = (out / "metrics.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in metrics.splitlines() if line.strip()]
        if [r["iteration"] for r in rows] != [1, 2, 3]:
            return False
        if not all(
            r["stage"] == "toys"
            and r["toy_count"] == 4
            and r["random_shapes"]
            and r["accepted_samples"] > 0
            and r["geometry_loss_coefficient"] > 0
            and r["odo_gain"] == 0
            for r in rows
        ):
            return False
        # Each pair of 64-step rollouts supplies one 128-step GRU update.
        if [r["odo_updates"] for r in rows] != [0, 1, 1]:
            return False
        if not all(math.isfinite(rows[1][key]) for key in ("odo_loss", "odo_grad")):
            return False
        ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        meta = ckpt["config"]["gru_odom"]
        saved = ckpt["gru_odom"]
        return bool(
            ckpt["iteration"] == rows[-1]["iteration"]
            and meta["joint"]
            and meta["gain"] == 0
            and saved["updates"] == rows[-1]["odo_updates"]
            and saved["optimizer"]["state"]
            and saved["model"]
            and all(
                torch.is_tensor(v) and torch.isfinite(v).all()
                for v in saved["model"].values()
            )
        )
    except (
        OSError,
        RuntimeError,
        EOFError,
        IndexError,  # Truncated archives can underflow the weights-only unpickler.
        pickle.UnpicklingError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ):
        return False


def launch(jobs, *, smoke=False):
    # Reserve every destination before spawning even the first worker. Training
    # requires an empty directory, so console logs are siblings of the run paths.
    for job in jobs:
        for dest in (job.output, job.log):
            if dest is not None and (dest.exists() or dest.is_symlink()):
                raise FileExistsError(f"Refusing to reuse {dest}. Choose a new --root.")
    workers = []
    with ExitStack() as stack:
        for job in jobs:
            if job.output is not None:
                job.output.mkdir(parents=True, exist_ok=False)
        logs = [stack.enter_context(job.log.open("xb")) for job in jobs]
        for job, log in zip(jobs, logs, strict=True):
            env = os.environ.copy()
            if job.gpu is not None:
                env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=job.gpu)
            process = subprocess.Popen(
                job.command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(f"PID {process.pid}  log {job.log}", flush=True)
            if smoke and job.gpu is not None:
                workers.append((job, process))
                continue
            status = process.poll()
            if status is not None:
                raise RuntimeError(
                    f"PID {process.pid} already exited ({status}). Check {job.log}."
                )
    if smoke:
        failed = []
        for job, process in workers:
            if process.wait() != 0 or not verify_smoke(job):
                failed.append(str(job.log))
        if failed:
            raise RuntimeError("SMOKE FAILED. Check " + ", ".join(failed))
        print(f"SMOKE PASS ({len(workers)} workers).")
    else:
        print(
            "PIDs only confirm process creation. Check the logs for the first update."
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("host", choices=JOBS, help="Local host profile")
    p.add_argument("--launch", action="store_true", help="Spawn instead of previewing")
    p.add_argument("--num-envs", type=int, default=256, help="Environments per GPU")
    p.add_argument(
        "--root",
        type=Path,
        default=ROOT / "runs" / "fresh13",
        help="Common output root, default <repository>/runs/fresh13",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Wait for short tests in <root>/smoke and verify their results",
    )
    p.add_argument("--monitor", action="store_true", help="Include the host dashboard")
    p.add_argument("--port", type=int, default=16011)
    args = p.parse_args(argv)
    if args.num_envs < 2 or not 1 <= args.port <= 65535:
        p.error("Use at least two environments and a port from 1 to 65535")
    jobs = list(plan(args))
    if args.monitor and not args.launch:
        # A dashboard restart must not touch any worker or write into its run.
        command = jobs[-1].command
        print(shlex.join(command), flush=True)
        return subprocess.run(command, cwd=ROOT, check=False).returncode
    print(f"{'LAUNCH' if args.launch else 'PREVIEW'}  working directory {ROOT}")
    if args.smoke:
        print(
            "Fresh-course smoke mode caps training at 3 × 64 steps and 16 environments."
        )
    for job in jobs:
        prefix = (
            ""
            if job.gpu is None
            else f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={job.gpu} "
        )
        print(prefix + shlex.join(job.command), flush=True)
    if args.launch:
        try:
            launch(jobs, smoke=args.smoke)
        except (OSError, RuntimeError) as exc:
            p.exit(
                1, f"{exc}\nNo processes were stopped. Check any PIDs printed above.\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
