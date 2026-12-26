"""Shared run settings and checkpoint helpers."""
import json
import os
import tomllib
import warnings
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import torch

from .model import LoNG

PHASE_ARGS = ("frequency_hz", "duty", "hind_shift", "right_shift", "sync_gain")
RISK_SCHEMA = "occupancy-v2"


def add_phase_args(parser):
    for name in (*PHASE_ARGS, "initial_phase"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)


def phase_overrides(cfg, options):
    for key in (*PHASE_ARGS, "initial_phase"):
        if options.get(key) is not None:
            cfg["robot" if key == "initial_phase" else "phase"][key] = options[key]


def load_config(path=None):
    """Use the bundled TOML in a wheel or the shared config in a checkout."""
    if path is None:
        package = Path(__file__).resolve().parent
        path = package / "configs" / "t1.toml"
        if not path.is_file():
            path = package.parent / "configs" / "t1.toml"
    with open(path, "rb") as f:
        return tomllib.load(f)


def upgrade_tof(cfg: dict) -> None:
    """Migrate only the old default raster in a loaded checkpoint.

    Both backends project the depth frame onto the same 40 x 30 grid, so
    saved network and optimizer tensors remain compatible.
    """
    camera = cfg["camera"]
    if cfg.get("explicit_tof_resolution") or (camera["width"], camera["height"]) != (72, 42):
        return
    warnings.warn(
        "Using 288x190 for tof_main in place of the checkpoint's legacy 72x42 resolution. "
        "The policy grid stays 40x30.",
        stacklevel=2,
    )
    camera.update(width=288, height=190)


def setup(device, threads, seed):
    if threads < 1 or seed < 0:
        raise ValueError("threads must be positive and seed nonnegative")
    torch.set_num_threads(threads)
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the PyTorch build and GPU.")
    torch.manual_seed(seed)


def make_model(cfg, device):
    train = cfg["train"]
    model = LoNG(hidden=train["hidden"], initial_std=train["initial_std"], use_risk_field="toy" in cfg)
    if model.risk_field is not None:
        schema = cfg.get("risk_schema")
        if schema not in (None, RISK_SCHEMA):
            raise ValueError(f"Unknown risk field schema: {schema!r}")
        model.risk_field.legacy_pooling = schema is None
        model.risk_field.frequency_hz = cfg["phase"]["frequency_hz"]
        weight = float(cfg.get("ppo", {}).get("risk_field", 0.25))
        if not isfinite(weight) or weight < 0:
            raise ValueError("risk weight must be finite and nonnegative")
        # Keep state_dict keys and Adam parameter order stable across resume
        # while bypassing even a previously trained residual at weight zero.
        model.risk_field.enabled = weight > 0
        model.risk_field.requires_grad_(weight > 0)
    return model.to(device)


def on_device(obs, device):
    return {k: t.to(device) for k, t in obs.items()}


def save(path, cfg, iteration, model, optimizer, curriculum):
    temp = path.with_suffix(".tmp")
    torch.save({"config": cfg, "iteration": iteration, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "curriculum": asdict(curriculum)}, temp)
    os.replace(temp, path)


def append_episodes(path, iteration, records):
    """One append per rollout. Keep each episode on its own complete JSONL line."""
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps(dict(iteration=iteration, **row), ensure_ascii=False,
                                     allow_nan=False) + "\n" for row in records)


def write_json(path, item, append=False):
    text = json.dumps(item, ensure_ascii=False, allow_nan=False)
    with Path(path).open("a" if append else "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text
