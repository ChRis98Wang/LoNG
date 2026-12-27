"""Size V19 on idle physical GPUs using fresh Isaac Lab runs. Preview by default."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

if __package__:
    from .train_fresh12 import ROOT, Job, launch
else:
    from train_fresh12 import ROOT, Job, launch


# These are physical indices from nvidia-smi. Pass UUIDs to CUDA.
PLAN = {"4004": {"precision": 2}, "2101": {"geometry": 3, "field": 1}}
PROBE_ITERS = 12
STEP = 32


@dataclass(frozen=True)
class Card:
    trial: str
    index: int
    uuid: str
    total: int


@dataclass(frozen=True)
class Measurement:
    trial: str
    envs: int
    steady_mib: float
    max_mib: int
    steps_per_s: float
    accepted_per_s: float
    updates_per_iter: float


def smi(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--format=csv,noheader,nounits", query],
        text=True,
        timeout=15,
    ).strip()


def idle(trial, index, target):
    fields = smi(index, "--query-gpu=uuid,memory.total").split(",")
    uuid, total = fields[0].strip(), int(fields[1])
    if not uuid.startswith("GPU-") or total < target + 2048:
        raise RuntimeError(
            f"GPU {index}: need at least 2 GiB free above target, total {total} MiB"
        )
    if smi(uuid, "--query-compute-apps=pid"):
        raise RuntimeError(
            f"GPU {index} ({trial}) already has compute clients. No jobs stopped."
        )
    return Card(trial, index, uuid, total)


def job(card, directory, envs, iters):
    out = directory / card.trial
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "long_t1.isaac.toy_train",
        "--leg-trial",
        card.trial,
        "--device",
        "cuda:0",
        "--num-envs",
        str(envs),
        "--steps",
        "64",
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
        "--iterations",
        str(iters),
        "--out",
        str(out),
    ]
    return Job(cmd, out.with_suffix(".log"), card.uuid, out)


def summarize(trial, envs, rows, samples, peak):
    if (
        len(rows) != PROBE_ITERS
        or len(samples) < 3
        or min(samples) <= 0
        or rows[-1].get("odo_updates", 0) < 1
        or not any(r.get("optimizer_steps") == 12 for r in rows[2:-1])
    ):
        raise RuntimeError(f"{trial}: incomplete GPU samples, GRU or full PPO update")
    for i, r in enumerate(rows, 1):
        if (
            r.get("iteration") != i
            or r.get("leg_trial") != trial
            or r.get("steps") != 64
            or r.get("num_envs") != envs
            or r.get("optimizer_steps_planned") != 12
            or (trial != "precision" and not r.get("active_toy", 0) > 0)
        ):
            raise RuntimeError(f"{trial}: unexpected workload at iteration {i}")
    # Row i+1 records wall time for row i, including its logging and checkpoint.
    used = rows[2:-1]
    wall = sum(r["previous_iter_wall_s"] for r in rows[3:])
    if not math.isfinite(wall) or wall <= 0:
        raise RuntimeError(f"{trial}: invalid wall time")
    return Measurement(
        trial,
        envs,
        statistics.median(samples),
        peak,
        sum(r["samples"] for r in used) / wall,
        sum(r["accepted_samples"] for r in used) / wall,
        statistics.mean(r["optimizer_steps"] for r in used),
    )


def probe(card, folder, envs):
    task = job(card, folder, envs, PROBE_ITERS)
    path = task.output / "metrics.jsonl"
    samples, peak = [], 0
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=card.uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID"
    )
    with (
        task.log.open("xb") as output,
        subprocess.Popen(
            task.command,
            env=env,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        ) as child,
    ):
        while child.poll() is None:
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                used = int(smi(card.uuid, "--query-gpu=memory.used"))
                peak = max(peak, used)
                if path.exists() and 2 <= path.read_bytes().count(b"\n") < PROBE_ITERS:
                    samples.append(used)
    if child.returncode:
        tail = task.log.read_bytes()[-16384:].lower()
        if any(
            key in tail
            for key in (
                b"cuda out of memory",
                b"cuda_error_out_of_memory",
                b"cuda error: out of memory",
            )
        ):
            print(
                f"{card.trial}: CUDA OOM at {envs}, trying fewer environments",
                flush=True,
            )
            return None
        raise RuntimeError(f"{card.trial} probe failed. Inspect {task.log}")
    return summarize(
        card.trial,
        envs,
        [json.loads(s) for s in path.read_text().splitlines()],
        samples,
        peak,
    )


def calibrate(cards, target, start, directory):
    """Measure every proposed size on all selected cards. Never deploy an extrapolation."""
    lo, hi, n = 64, 2048, start
    for _ in range(5):
        if not lo <= n <= hi:
            break
        folder = directory / f"envs-{n}"
        folder.mkdir()
        print(f"Probing {n} envs per GPU, logs in {folder}", flush=True)
        for c in cards:
            if idle(c.trial, c.index, target) != c:
                raise RuntimeError(f"GPU {c.index} identity changed")
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            results = list(pool.map(partial(probe, folder=folder, envs=n), cards))
        for r in results:
            if r is not None:
                print(
                    f"{r.trial}: {r.steady_mib / 1024:.2f} GiB median, {r.max_mib / 1024:.2f} GiB max sampled, "
                    f"{r.steps_per_s:.0f} steps/s, {r.accepted_per_s:.0f} accepted/s, "
                    f"{r.updates_per_iter:.2f}/12 PPO",
                    flush=True,
                )
        (folder / "measurements.json").write_text(
            json.dumps(
                [
                    asdict(r) if r else {"trial": c.trial, "oom": True}
                    for c, r in zip(cards, results, strict=True)
                ],
                indent=2,
                allow_nan=False,
            )
        )
        if None in results:
            hi = n - STEP
            estimate = n * 0.8
        else:
            ratios = [
                max(r.steady_mib / target, r.max_mib / (c.total - 2048))
                for c, r in zip(cards, results, strict=True)
            ]
            over = any(
                r.steady_mib > target + 1024 or r.max_mib > c.total - 2048
                for c, r in zip(cards, results, strict=True)
            )
            if not over and all(r.steady_mib >= target - 1024 for r in results):
                return n
            if over:
                hi = n - STEP
            else:
                lo = n + STEP
            estimate = n / max(ratios)
        n = min(hi, max(lo, STEP * round(estimate / STEP)))
    raise RuntimeError(
        f"No shared measured size within ±1 GiB and 2 GiB headroom. See {directory}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("host", choices=PLAN)
    parser.add_argument("--jobs", nargs="+", help="Subset of this host's trials")
    parser.add_argument("--target-gib", type=float, default=20)
    parser.add_argument(
        "--start-envs", type=int, help="First probe only, multiple of 32"
    )
    parser.add_argument("--root", type=Path, default=ROOT / "runs/leg19")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--probe", action="store_true", help="Calibrate without launching production"
    )
    mode.add_argument(
        "--launch",
        action="store_true",
        help="Calibrate, then start 50000 fresh iterations",
    )
    a = parser.parse_args(argv)
    start = (
        a.start_envs if a.start_envs is not None else (608 if a.host == "4004" else 576)
    )
    if not 64 <= start <= 2048 or start % STEP or not 2 <= a.target_gib <= 1024:
        parser.error(
            "Expected 64–2048 environments in steps of 32 and a finite GPU target in GiB"
        )
    target = round(a.target_gib * 1024)
    mapping = PLAN[a.host]
    names = a.jobs or list(mapping)
    if len(names) != len(set(names)) or not set(names) <= mapping.keys():
        parser.error(f"Choose unique jobs from {list(mapping)}")
    root = a.root.expanduser().resolve() / a.host
    for name in names:
        print(
            f"{a.host}/{mapping[name]} {name}  first probe={start}  target={a.target_gib:g} GiB  out={root / name}"
        )
    if not (a.launch or a.probe):
        print(
            "Preview only. --probe measures, --launch measures then starts fresh workers."
        )
        return
    if a.launch:
        for name in names:
            for path in (root / name, root / f"{name}.log"):
                if path.exists() or path.is_symlink():
                    raise FileExistsError(
                        f"Refusing to reuse {path}. Choose another --root."
                    )
    cards = [idle(name, mapping[name], target) for name in names]
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="calibration-", dir=root))
    n = calibrate(cards, target, start, directory)
    print(f"Verified {n} environments/GPU, {n * 64} samples/iteration", flush=True)
    if a.launch:
        if any(idle(c.trial, c.index, target) != c for c in cards):
            raise RuntimeError("GPU mapping changed after probes")
        launch([job(c, root, n, 50_000) for c in cards])


if __name__ == "__main__":
    main()
