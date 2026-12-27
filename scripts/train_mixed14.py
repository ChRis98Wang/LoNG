"""Continue the selected LoNG tasks in new mixed14 directories on one host.

Preview without flags or validate input and output paths with --check.
--launch --smoke waits for three new updates per worker.
--launch --monitor starts production and the local dashboard. --monitor alone
reads existing runs. No mode stops or overwrites a prior run.
"""

import argparse
import json
import math
import os
import pickle
import shlex
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from .train_fresh12 import JOBS, ROOT, Job, launch
else:
    from train_fresh12 import JOBS, ROOT, Job, launch

    sys.path.insert(0, str(ROOT))

END = 50_000
BAD_DATA = (
    OSError,
    RuntimeError,
    EOFError,
    pickle.UnpicklingError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
)


def plan(args):
    root = args.root.expanduser().resolve()
    source = args.source_root.expanduser().resolve() / args.host
    directory = (root / "smoke" if args.smoke else root) / args.host
    monitor = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/monitor_long.py"),
        "--port",
        str(args.port),
    ]
    for gpu, name, label, _ in JOBS[args.host]:
        if args.jobs and name not in args.jobs:
            continue
        out = directory / name
        command = [
            sys.executable,
            "-u",
            "-m",
            "long_t1.isaac.toy_train",
            "--mixed-course",
            "--resume",
            str(source / name / "latest.pt"),
            "--out",
            str(out),
            "--device",
            "cuda:0",
            "--iterations",
            str(END),
        ]
        if args.num_envs is not None:
            command.extend(["--num-envs", str(args.num_envs)])
        if args.smoke:
            command.append("--smoke")
        monitor.extend(["--run", gpu, f"{args.host} · {label}", str(out)])
        yield Job(command, out.with_suffix(".log"), gpu, out)
    if args.monitor:
        yield Job(monitor, directory / f"monitor-{args.port}.log")


def check_identity(cfg, name):
    method = "clearance" if name in ("spatial", "locked") else name
    control = name if name in ("spatial", "locked") else "free"
    actual = (
        cfg.get("placement", {}).get("method", "risk"),
        cfg.get("foothold_control", "free"),
    )
    if actual != (method, control):
        raise ValueError(f"{name} expects {(method, control)}, got {actual}")


def inspect_source(path, name, smoke):
    import torch

    from long_t1.isaac.mixed import validate_source

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    validate_source(checkpoint)
    check_identity(checkpoint["config"], name)
    if not 0 <= checkpoint["config"]["gru_odom"]["gain"] <= 1:
        raise ValueError("Invalid source GRU gain")
    start = checkpoint["iteration"]
    if start + (3 if smoke else 1) > END:
        raise ValueError(f"Insufficient updates remaining from {start} to {END}")
    return start, checkpoint["gru_odom"]["updates"]


def preflight(jobs, args):
    """Check every selected input and destination before opening any logs."""
    baselines = {}
    errors = []
    for job in jobs:
        for path in (job.output, job.log):
            if path is not None and (path.exists() or path.is_symlink()):
                errors.append(f"Refusing to reuse {path}. Choose a new --root.")
        if job.output is None:
            continue
        source = Path(job.command[job.command.index("--resume") + 1])
        if not source.is_file():
            errors.append(f"Missing {source}. Check --source-root and the latest save.")
            continue
        try:
            baselines[job.output] = inspect_source(source, job.output.name, args.smoke)
        except BAD_DATA as exc:
            errors.append(f"Invalid checkpoint {source} ({exc})")
    if args.monitor:
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", args.port))
        except OSError as exc:
            errors.append(
                f"Dashboard port {args.port} unavailable ({exc}). Choose --port."
            )
    if errors:
        raise ValueError("\n".join(errors))
    for folder, (iteration, updates) in baselines.items():
        print(
            f"{folder.name} · source iteration {iteration}, GRU updates {updates}",
            flush=True,
        )
    return baselines


def verify_smoke(folder, baseline):
    import torch

    start, updates = baseline
    text = (folder / "metrics.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if [row["iteration"] for row in rows] != [start + 1, start + 2, start + 3]:
        raise ValueError(
            "Expected three new consecutive iterations. Check the source checkpoint."
        )
    if not all(
        row["mixed_course"] == 1
        and 0 < row["active_toy"] <= 1
        and row["geometry_loss_coefficient"] > 0
        and row["accepted_samples"] > 0
        and 0 <= row["odo_gain"] <= 1
        for row in rows
    ):
        raise ValueError(
            "Missing toy lanes, geometry supervision, PPO samples or valid GRU gain"
        )
    if not any(
        row["odo_updates"] > updates
        and math.isfinite(row.get("odo_loss", math.nan))
        and math.isfinite(row.get("odo_grad", math.nan))
        for row in rows
    ):
        raise ValueError("No successful GRU update after migration")
    data = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    cfg = data["config"]
    check_identity(cfg, folder.name)
    saved = data["gru_odom"]
    if not (
        data["iteration"] == start + 3
        and cfg["toy"]["curriculum"]["profile"] == "mixed14"
        and data["model"]
        and data["optimizer"]["state"]
        and saved["updates"] == rows[-1]["odo_updates"] > updates
        and saved["optimizer"]["state"]
        and saved["model"]
        and all(torch.isfinite(t).all() for t in saved["model"].values())
    ):
        raise ValueError("Final mixed checkpoint incomplete or out of sync")


def smoke(jobs, baselines):
    """Run all short workers concurrently. Wait for all before signalling success."""
    workers = []
    errors = []
    with ExitStack() as stack:
        for job in jobs:
            job.output.mkdir(parents=True, exist_ok=False)
        logs = [stack.enter_context(job.log.open("xb")) for job in jobs]
        for job, log in zip(jobs, logs, strict=True):
            env = dict(
                os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=job.gpu
            )
            try:
                worker = subprocess.Popen(
                    job.command,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                errors.append(f"{job.log} ({exc})")
                break
            workers.append((job, worker))
            print(f"PID {worker.pid}  log {job.log}", flush=True)
        for job, worker in workers:
            try:
                status = worker.wait()
                if status:
                    raise RuntimeError(f"exit {status}")
                verify_smoke(job.output, baselines[job.output])
            except BAD_DATA as exc:
                errors.append(f"{job.log} ({exc})")
    if errors:
        raise RuntimeError("SMOKE FAILED\n" + "\n".join(errors))
    print(f"SMOKE PASS ({len(workers)} workers).")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("host", choices=JOBS)
    p.add_argument(
        "--jobs", nargs="+", help="Space-separated subset of this host's task names"
    )
    p.add_argument("--source-root", type=Path, default=ROOT / "runs/fresh13")
    p.add_argument("--root", type=Path, default=ROOT / "runs/mixed14")
    p.add_argument("--num-envs", type=int, help="Override checkpoint environment count")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--launch", action="store_true")
    action.add_argument(
        "--check", action="store_true", help="Validate locally without starting jobs"
    )
    p.add_argument(
        "--smoke", action="store_true", help="Test in a separate <root>/smoke directory"
    )
    p.add_argument("--monitor", action="store_true")
    p.add_argument("--port", type=int, default=16012)
    args = p.parse_args(argv)
    names = [entry[1] for entry in JOBS[args.host]]
    if args.jobs and (
        set(args.jobs) - set(names) or len(set(args.jobs)) != len(args.jobs)
    ):
        p.error(f"Choose unique tasks from {', '.join(names)}")
    if not 1 <= args.port <= 65535 or (args.num_envs is not None and args.num_envs < 2):
        p.error("Use at least 2 environments and a port from 1 to 65535")
    if args.launch and args.monitor and args.smoke:
        p.error("Use --monitor with production or after the smoke test")
    jobs = list(plan(args))
    if args.monitor and not (args.launch or args.check):
        return subprocess.run(jobs[-1].command, cwd=ROOT, check=False).returncode
    operation = "LAUNCH" if args.launch else "CHECK" if args.check else "PREVIEW"
    print(f"{operation}  working directory {ROOT}")
    for job in jobs:
        prefix = (
            f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={job.gpu} "
            if job.gpu
            else ""
        )
        print(prefix + shlex.join(job.command), flush=True)
    if args.launch or args.check:
        try:
            baselines = preflight(jobs, args)
            if args.check:
                print(f"CHECK PASS ({len(baselines)} sources). No workers started.")
                return 0
            if args.smoke:
                smoke(jobs, baselines)
            else:
                launch(jobs)
        except (ValueError, RuntimeError, OSError) as exc:
            p.exit(
                1,
                f"{exc}\nNo existing jobs were stopped. Check any PIDs printed above.\n",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
