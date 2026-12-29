"""Preview or launch this host's Precision Field comparisons from one Predict checkpoint.

Run with python -m scripts.train_head from the repository root. Preview is
read-only and needs neither a trained checkpoint nor a GPU.
"""

import argparse
import hashlib
import shlex
import sys
from pathlib import Path

from long_t1.isaac import precision_train

from .train_fresh12 import Job, launch
from .train_leg19 import smi

CARDS = {
    "4004": {"target": 2, "full": 0},
    "2101": {"risk": 1, "map": 3, "lead": 4, "map-lead": 5},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=CARDS)
    parser.add_argument("--root", type=Path, default=Path("runs/warm"))
    parser.add_argument(
        "--source", type=Path, help="Default ROOT/common/predict/passed.pt"
    )
    parser.add_argument("--only", choices=precision_train.VARIANTS, nargs="+")
    parser.add_argument("--clock-gait", action="store_true", help="Use a clock-gait Predict source")
    parser.add_argument("--num-envs", type=int, default=544)
    parser.add_argument("--iterations", type=int, default=50000)
    parser.add_argument(
        "--launch", action="store_true", help="Require an eligible source and idle GPUs"
    )
    args = parser.parse_args(argv)
    cards = CARDS[args.host]
    if args.only and set(args.only) - cards.keys():
        parser.error(f"{args.host} supports {', '.join(cards)}")
    if args.num_envs < 4 or args.num_envs % 4:
        parser.error("--num-envs must be a positive multiple of 4")
    root = args.root.expanduser().resolve()
    source = (args.source or root / "common/predict/passed.pt").expanduser().resolve()
    if args.launch:
        import torch

        from long_t1.run import make_model

        with source.open("rb") as stream:
            print("Predict SHA256", hashlib.file_digest(stream, "sha256").hexdigest())
        parent = torch.load(source, map_location="cpu", weights_only=True)

    jobs = []
    for variant, gpu in cards.items():
        if args.only and variant not in args.only:
            continue
        out = root / variant
        flags = [
            "--root",
            str(out),
            "--source",
            str(source),
            "--stage",
            "field",
            "--variant",
            variant,
            "--device",
            "cuda:0",
            "--iterations",
            str(args.iterations),
            "--num-envs",
            str(args.num_envs),
        ]
        if args.clock_gait:
            flags.append("--clock-gait")
        options = precision_train.parse(flags)
        cmd = [sys.executable, "-u", "-m", "long_t1.isaac.precision_train", *flags]
        print(f"GPU {gpu} / {variant}    {shlex.join(cmd)}")
        if args.launch:
            cfg = precision_train.settings(options)
            precision_train.transfer(cfg, make_model(cfg, "cpu"), parent)
            uuid = smi(gpu, "--query-gpu=uuid")
            if not uuid.startswith("GPU-") or smi(uuid, "--query-compute-apps=pid"):
                raise RuntimeError(
                    f"GPU {gpu} unavailable or busy. No jobs started or stopped."
                )
            jobs.append(Job(cmd, out / "console.log", uuid, out / "field"))
    if args.launch:
        launch(jobs)
    else:
        print(
            "Preview only. Pass --launch to check weights, GPUs and destinations before starting."
        )


if __name__ == "__main__":
    main()
