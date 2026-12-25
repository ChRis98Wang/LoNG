"""CLI entrypoint for LoNG-Toy-T1-v0 wired to real ChRis98Wang/LoNG `long_t1.train.run` + Risk Field."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Sequence

import yaml

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from . import toy_register  # noqa: F401 - registers LoNG-Toy-T1-v0


def load_settings(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        if tomllib is None:
            raise RuntimeError("Python 3.11+ tomllib required to read TOML configs")
        return tomllib.loads(text)
    return yaml.safe_load(text)


def resolve_long_train_entry() -> Any:
    """Resolve the real training runner in ChRis98Wang/LoNG (`long_t1.train.run`)."""
    from .. import train as long_train

    if hasattr(long_train, "run"):
        return long_train.run
    if hasattr(long_train, "run_training"):
        return long_train.run_training
    raise AttributeError(
        "Could not find `run` (or `run_training`) in `long_t1.train`. "
        "Ensure you are running inside ChRis98Wang/LoNG."
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train LoNG-Toy-T1-v0 on GPU with Risk Field + aligned T1-V2 DR")
    parser.add_argument("--config", type=Path, default=Path("configs/toy_isaac.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="Short GPU smoke test (16 envs, 3 iterations)")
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
    from .toy_register import launch_toy

    train_fn = resolve_long_train_entry()
    sig = inspect.signature(train_fn)
    seed = int(train_cfg.get("seed", 2026))

    with launch_toy(settings, seed) as env:
        adapter = PPOAdapter(env)
        params = list(sig.parameters.keys())
        if len(params) >= 2 and params[0] in ("env", "adapter", "envs"):
            train_fn(adapter, settings)
        elif "env" in params:
            train_fn(settings, env=adapter)
        else:
            train_fn(adapter, settings)


if __name__ == "__main__":
    main()
