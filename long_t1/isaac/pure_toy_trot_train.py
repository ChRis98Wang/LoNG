"""CLI entrypoint for pure LoNG 7-terrain + Toy special foothold + universal Trot training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .toy_train import load_settings, resolve_long_train_entry
from . import pure_toy_trot_register  # noqa: F401 - registers LoNG-Pure-Toy-Trot-T1-v0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train LoNG-Pure-Toy-Trot-T1-v0 (7 terrains + toy foothold + universal trot)")
    parser.add_argument("--config", type=Path, default=Path("configs/t1_pure_toy_trot.toml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    train_cfg = settings.setdefault("train", {})
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.num_envs is not None:
        train_cfg["num_envs"] = args.num_envs
    if args.iterations is not None:
        train_cfg["iterations"] = args.iterations
    if args.device is not None:
        train_cfg["device"] = args.device
    if args.smoke:
        train_cfg["num_envs"] = min(int(train_cfg.get("num_envs", 16)), 16)
        train_cfg["iterations"] = min(int(train_cfg.get("iterations", 3)), 3)

    from .env import PPOAdapter
    from .pure_toy_trot_register import launch_pure_toy_trot

    train_fn = resolve_long_train_entry()
    seed = int(train_cfg.get("seed", 2026))
    with launch_pure_toy_trot(settings, seed) as env:
        adapter = PPOAdapter(env)
        train_fn(adapter, settings)


if __name__ == "__main__":
    main()
