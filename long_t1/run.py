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
from .placement import SCHEMA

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
    control = cfg.get("foothold_control", "free")
    if control != "free" and (
        control not in ("locked", "spatial") or cfg.get("placement", {}).get("method") not in
        ("probability", "clearance") or cfg["phase"]["sync_gain"] or "pff" in cfg
    ):
        raise ValueError("Locked footholds require E/F and a sensor-only phase clock")
    if "pff" in cfg:
        from .pff import PFF

        if ("toy" not in cfg or "placement" in cfg or cfg["ppo"].get("risk_field") != 0
                or cfg["pff"] != {"schema": "t1-pff-v1", "recent": 64, "long": 136}
                or train["hidden"] != 448):
            raise ValueError("Incompatible PFF architecture or competing placement/risk head")
        return PFF(initial_std=train["initial_std"]).to(device)
    placement = cfg.get("placement")
    if placement is not None:
        if "toy" not in cfg or placement.get("schema") != SCHEMA or cfg["ppo"].get("risk_field") != 0:
            raise ValueError("Incompatible placement checkpoint or competing Risk Field")
        if not cfg["phase"]["encode_duty"] and cfg["phase"]["duty"] != 0.6:
            raise ValueError("Non-default duty requires encoded gait phase")
    trial = cfg.get("leg_trial")
    if trial is not None:
        expected = {"precision": "locked", "geometry": "spatial", "field": "spatial"}
        if (expected.get(trial) != control or not placement or placement["method"] != "clearance"
                or cfg.get("leg_schema") != "leg19-v1"):
            raise ValueError("Invalid V19 leg experiment or incompatible checkpoint")
    variant = cfg.get("actor_variant")
    if any(k in cfg for k in ("actor_control", "actor_variant", "actor_condition_width")):
        from .foot_head import CONTROL, VARIANTS, condition_width

        if (not cfg.get("precision_stage") or cfg.get("actor_control") != CONTROL
                or variant not in VARIANTS or cfg.get("actor_condition_width") != condition_width(variant)):
            raise ValueError("Invalid Precision actor metadata")
    clock_gait = None
    if "clock_gait" in cfg or "clock_gait_width" in cfg:
        from .clock_gait import SCHEMA as GAIT_SCHEMA
        from .clock_gait import WIDTH, ClockGait
        from .isaac.precision_control import APPROACH_CONTROL

        if (cfg.get("clock_gait") != GAIT_SCHEMA or cfg.get("clock_gait_width") != WIDTH
                or not variant or cfg.get("park_control") != APPROACH_CONTROL
                or not cfg["phase"]["encode_duty"] or cfg["robot"]["lift_bias_m"]):
            raise ValueError("Incompatible clock gait configuration")
        clock_gait = ClockGait(cfg["phase"]["frequency_hz"], cfg["task"]["pos_tol_m"], cfg["task"]["yaw_tol_rad"])
    model = LoNG(
        clock_gait=clock_gait,
        actor_variant=variant,
        leg_trial=trial,
        hidden=train["hidden"], initial_std=train["initial_std"], foothold_control=control,
        use_risk_field="toy" in cfg and placement is None,
        placement_method=placement["method"] if placement is not None else None,
        action_scale=cfg.get("robot", {}).get("action_scale", (0.20, 0.28, 0.32)),
    )
    if cfg.get("precision_stage"):
        from .isaac.precision_course import SCHEMA as COURSE_SCHEMA
        from .isaac.precision_course import TRIAL

        stage = cfg["precision_stage"]
        if cfg.get("precision_schema") != COURSE_SCHEMA or stage not in TRIAL or TRIAL[stage] != trial:
            raise ValueError("Incompatible Precision stage and placement head")
        model.precision_stage = model.placement.precision_stage = stage
        if stage == "field":
            gain = float(cfg.get("field_gain", 1.0))
            if not 0.0 <= gain <= 1.0:
                raise ValueError("Invalid event and actor conditioning gain")
            model.placement.field_gain = gain
        if stage in ("park", "place"):
            model.placement.predict = None
        if stage == "park":
            model.placement.adjust = None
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


def save(path, cfg, iteration, model, optimizer, curriculum, *, gru_odom=None):
    temp = path.with_suffix(".tmp")
    data = {"config": cfg, "iteration": iteration, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "curriculum": asdict(curriculum)}
    if ("gru_odom" in cfg) != (gru_odom is not None):
        raise ValueError("Refusing to save an incomplete GRU checkpoint")
    if gru_odom is not None:
        data["gru_odom"] = gru_odom
    torch.save(data, temp)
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
