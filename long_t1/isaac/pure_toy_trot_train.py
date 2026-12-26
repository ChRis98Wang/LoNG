"""Standalone CLI entrypoint for pure LoNG 7-terrain (up to 96 toys) + universal Trot on Newton MJWarp."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import torch

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from .. import train as long_train
from ..ppo import PPOConfig
from ..run import load_config, make_model, setup
from . import pure_toy_trot_register  # noqa: F401 - registers LoNG-Pure-Toy-Trot-T1-v0


def _load_settings(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        if tomllib is None:
            raise RuntimeError("Python 3.11+ tomllib required to read TOML configs")
        return tomllib.loads(text)
    import yaml

    return yaml.safe_load(text) or {}


def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def _build_ppo_cfg(cfg: dict) -> PPOConfig:
    train = cfg["train"]
    ppo_raw = dict(cfg["ppo"])
    if "gamma" in ppo_raw and not isinstance(ppo_raw["gamma"], tuple):
        ppo_raw["gamma"] = tuple(float(v) for v in ppo_raw["gamma"])
    if "lam" in ppo_raw and not isinstance(ppo_raw["lam"], tuple):
        ppo_raw["lam"] = tuple(float(v) for v in ppo_raw["lam"])
    allowed = set(PPOConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in ppo_raw.items() if k in allowed}
    filtered["epochs"] = int(train["epochs"])
    filtered["minibatches"] = int(train["minibatches"])
    return PPOConfig(**filtered)


def main(argv: Sequence[str] | None = None, *, precision=False) -> None:
    parser = argparse.ArgumentParser(
        description="Train LoNG-Precision-T1-v0"
        if precision
        else "Train LoNG-Pure-Toy-Trot-T1-v0 (7 terrains up to 96 toys + universal trot)"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/t1_precision.toml" if precision else "configs/t1_pure_toy_trot.toml"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/long_precision" if precision else "runs/long_pure_toy_trot")
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--minibatches", type=int)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--layout-seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    latest = args.out / "latest.pt"
    if latest.exists() and (args.resume is None or latest.resolve() != args.resume.resolve()):
        raise FileExistsError(f"Refusing to overwrite {latest}. Choose --resume or a new --out.")
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if ckpt is not None:
        cfg = ckpt["config"]
        if cfg.get("actor_schema") != "t1-odo-z-v1":
            raise ValueError("Legacy ground-truth inputs are incompatible. Train this task from scratch.")
    else:
        cfg = _deep_merge(load_config(None), _load_settings(args.config))
        cfg["backend"] = "isaaclab"
    if ckpt is not None and precision != ("precision" in cfg):
        raise ValueError("Select the task that created this checkpoint")
    if precision and ckpt is None:
        cfg["precision"] = True
    cfg.setdefault("isaac", {})["physics"] = "newton_mjwarp"

    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["camera"]["max_depth"] = 6.0
    train = cfg["train"]
    if args.minibatches is not None:
        train["minibatches"] = args.minibatches
    if args.scene is not None:
        cfg["task"]["scene"] = args.scene
    if args.seed is not None:
        train["seed"] = args.seed
    if args.num_envs is not None:
        train["num_envs"] = args.num_envs
    if args.steps is not None:
        train["steps"] = args.steps
    if args.iterations is not None:
        train["iterations"] = args.iterations
    if args.device is not None:
        train["device"] = args.device
    if args.layout_seed is not None:
        cfg["isaac"]["layout_seed"] = args.layout_seed
        if "toy" in cfg:
            cfg["toy"]["scene"]["layout_seed"] = args.layout_seed
    if args.smoke:
        train["num_envs"] = min(int(train.get("num_envs", 16)), 16)
        train["steps"] = min(int(train.get("steps", 16)), 16)
        train["iterations"] = min(int(train.get("iterations", 3)), 3)
        train["minibatches"] = min(int(train.get("minibatches", 2)), 2)

    start = int(ckpt["iteration"]) if ckpt is not None else 0
    device = str(train["device"])
    seed = int(train["seed"]) + start
    setup(device, int(train.get("threads", 1)), seed)
    ppo = _build_ppo_cfg(cfg)
    model = make_model(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train["lr"]))
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])

    from .env import PPOAdapter
    from .pure_toy_trot_register import launch_pure_toy_trot

    if precision:
        from .precision_train import launch_precision

        launcher = launch_precision
    else:
        launcher = launch_pure_toy_trot
    with launcher(cfg, seed) as raw:
        env = PPOAdapter(raw)
        long_train.run(env, cfg, model, optimizer, ppo, args.out, start, ckpt)


if __name__ == "__main__":
    main()
