"""Shared run settings and checkpoint helpers."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import tomllib

import torch

from .model import LoNG

PHASE_ARGS = ("frequency_hz", "duty", "hind_shift", "right_shift", "sync_gain")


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


def setup(device, threads, seed):
    if threads < 1 or seed < 0:
        raise ValueError("threads must be positive and seed nonnegative")
    torch.set_num_threads(threads)
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the PyTorch build and GPU.")
    torch.manual_seed(seed)


def make_model(cfg, device):
    train = cfg["train"]
    return LoNG(hidden=train["hidden"], initial_std=train["initial_std"]).to(device)


def on_device(obs, device):
    return {k: t.to(device) for k, t in obs.items()}


def save(path, cfg, iteration, model, optimizer, curriculum):
    temp = path.with_suffix(".tmp")
    torch.save(dict(config=cfg, iteration=iteration, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), curriculum=asdict(curriculum)), temp)
    os.replace(temp, path)


def write_json(path, item, append=False):
    text = json.dumps(item, ensure_ascii=False, allow_nan=False)
    with Path(path).open("a" if append else "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text
