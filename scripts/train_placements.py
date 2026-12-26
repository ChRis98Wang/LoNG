"""Queue independent foothold experiments, one process per GPU. No DDP or shared gradients."""

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("probability", "clearance", "swing", "direct")
AVAILABLE = METHODS + ("pff15",)


def _devices(requested: str) -> list[str]:
    """Translate logical CUDA indices without escaping an inherited visibility mask."""
    raw = [value.strip() for value in requested.split(",")]
    if not all(value.isdecimal() for value in raw):
        raise ValueError("--gpus requires comma-separated nonnegative indices")
    indices = [int(value) for value in raw]
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        devices = [str(index) for index in indices]
    else:
        visible = [value.strip() for value in mask.split(",")]
        if not all(v.isdecimal() or v.startswith(("GPU-", "MIG-")) for v in visible):
            raise ValueError("CUDA_VISIBLE_DEVICES is empty, disabled or invalid")
        if max(indices) >= len(visible):
            raise ValueError("--gpus index outside CUDA_VISIBLE_DEVICES")
        devices = [visible[index] for index in indices]
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate GPU assignment")
    return devices


def _command(args: argparse.Namespace, method: str) -> list[str]:
    # Matrix jobs have unique directories and independent checkpoints.
    name = method
    method, _, control = name.partition("-")
    options = ["--foothold-control", control, "--epochs", "3", "--lr", "2e-5"] if control else []
    return [
        sys.executable,
        "-u",
        "-m",
        "long_t1.isaac.toy_train",
        "--foothold-method",
        method,
        "--scene",
        "curriculum",
        "--num-envs",
        str(args.envs),
        "--steps",
        str(args.steps if args.steps is not None else (32 if method == "pff15" else 64)),
        "--minibatches",
        str(args.minibatches),
        "--iterations",
        str(args.iterations),
        "--seed",
        str(args.seed),
        "--layout-seed",
        str(args.layout_seed),
        "--out",
        str(args.out / name),
        "--device",
        "cuda:0",
        *options,
    ]


def _check_output(path: Path) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise FileExistsError(f"Refusing to overwrite {path}. Choose a new --out.")


def _stop(processes: list[subprocess.Popen]) -> None:
    # Each training process owns a session, including any simulator subprocesses.
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for proc in processes:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def _run(args: argparse.Namespace, devices: list[str]) -> int:
    pending = deque(args.methods)
    active = {}
    failed = False
    cancelled = 0

    def cancel(signum, _frame):
        nonlocal cancelled
        cancelled = signum

    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while pending or active:
            for device in devices:
                if cancelled:
                    return 128 + cancelled
                if device in active:
                    name, proc = active[device]
                    code = proc.poll()
                    if code is None:
                        continue
                    del active[device]
                    failed |= code != 0
                    print(f"{name} exited with code {code}", flush=True)
                if not pending:
                    continue
                name = pending.popleft()
                out = args.out / name
                out.mkdir(parents=True, exist_ok=True)
                _check_output(out)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                log = out / "train.log"
                print(f"GPU {device} running {name} -> {log}", flush=True)
                with log.open("x") as stream:
                    proc = subprocess.Popen(
                        _command(args, name),
                        cwd=ROOT,
                        env=env,
                        start_new_session=True,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                    active[device] = name, proc
            if active:
                time.sleep(0.25)
        return int(failed)
    finally:
        _stop([proc for _, proc in active.values()])
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0", help="Logical indices within CUDA_VISIBLE_DEVICES, e.g. 0,1")
    parser.add_argument("--methods", nargs="+", help="Subset of " + ",".join(AVAILABLE))
    parser.add_argument("--lock-matrix", action="store_true",
                        help="Cross E/F with free, locked and spatial (3 epochs at 2e-5)")
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--steps", type=int, help="Override every rollout length (PFF15 32, others 64)")
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--layout-seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("runs/placements"))
    parser.add_argument("--dry-run", action="store_true", help="Preview commands without writing files")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if args.lock_matrix and args.methods:
        parser.error("--lock-matrix defines its own methods")
    args.methods = args.methods or METHODS
    args.methods = [name.strip() for group in args.methods for name in group.split(",")]
    if len(set(args.methods)) != len(args.methods) or any(name not in AVAILABLE for name in args.methods):
        parser.error("--methods must be a unique subset of " + ",".join(AVAILABLE))
    if args.lock_matrix:
        args.methods = [f"{method}-{control}" for control in ("free", "locked", "spatial")
                        for method in ("probability", "clearance")]
    if min(args.envs, 64 if args.steps is None else args.steps, args.minibatches, args.iterations) < 1:
        parser.error("Environment, step, minibatch and iteration counts must be positive")
    try:
        devices = _devices(args.gpus)
        for method in args.methods:
            _check_output(args.out / method)
        if args.dry_run:
            print("Independent runs, no DDP. Queued jobs use the next free GPU at runtime.")
            for i, method in enumerate(args.methods):
                device = devices[i % len(devices)]
                print(f"CUDA_VISIBLE_DEVICES={shlex.quote(device)} {shlex.join(_command(args, method))}")
            return 0
        return _run(args, devices)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
