"""Q1 model provenance, batched sensor preparation, and portable checkpoint loading."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import torch

from q1_core import ACTION_SCALE, JOINTS, NOMINAL, SOLE_CENTER, SOLE_POINTS, Camera
from q1_core.prepare import MODEL_REVISION, load_model
from q1_core.registry import INPUT_VERSION, task_spec

from .geometry import RobotSpec
from .model import LoNGQ1
from .sensors import SensorGrid

LEGACY_CHECKPOINT = "long-q1-sensor-ppo-v1"
CHECKPOINT = "long-q1-soft-risk-ppo-v2"


def make_spec(path):
    return RobotSpec.from_xml(load_model(path), JOINTS, NOMINAL, ACTION_SCALE, SOLE_POINTS, SOLE_CENTER)


def stack(rows, device):
    first = rows[0]
    return {key: torch.as_tensor(np.stack([row[key] for row in rows]), device=device) for key in first}


def append_rows(path, rows):
    if rows:
        with Path(path).open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")


def save_checkpoint(path, model, spec, camera, settings, optimizer, curriculum, iteration):
    payload = {
        "schema": CHECKPOINT, "model_revision": MODEL_REVISION,
        "actor_input_version": INPUT_VERSION,
        "geometry": spec.dictionary(), "camera": asdict(camera),
        "settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "curriculum": curriculum.state(), "iteration": int(iteration),
        "torch_rng": torch.get_rng_state(),
    }
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def make_model(spec, settings, device):
    if not np.isfinite(settings["risk_weight"]) or settings["risk_weight"] < 0.:
        raise ValueError("risk weight must be finite and nonnegative")
    return LoNGQ1(
        spec, hidden=settings["hidden"], initial_std=settings["initial_std"],
        risk_enabled=settings["risk_weight"] > 0, risk_scale=settings["risk_scale"],
    ).to(device)


def load_checkpoint(path, device="cpu", *, resume=False):
    """Load v2 strictly or use the shared v1 actor weights for soft-risk inference."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    schema = data.get("schema")
    if schema not in (CHECKPOINT, LEGACY_CHECKPOINT) or data.get("model_revision") != MODEL_REVISION:
        raise ValueError("checkpoint must use the Q1 LoNG sensor schema and pinned Q1 V3 model")
    if schema == CHECKPOINT and data.get("actor_input_version") != INPUT_VERSION:
        raise ValueError("checkpoint Q1 actor input version is incompatible")
    if schema == LEGACY_CHECKPOINT and resume:
        raise ValueError("v1 uses a different reward and actor architecture. Use v1 for evaluation or shadow and start a v2 training run.")
    if schema == LEGACY_CHECKPOINT:
        data["settings"] = dict(data["settings"], task="legacy")
    settings = data["settings"]
    task_spec("long", settings["task"])
    spec = RobotSpec(**data["geometry"])
    camera = Camera(**data["camera"])
    model = make_model(spec, settings, device)
    weights = data["model"]
    if schema == LEGACY_CHECKPOINT:
        weights = {name: value for name, value in weights.items()
                   if not name.startswith(("footholds.", "risk_field.residual."))}
        if model.risk_field is not None:
            weights["risk_field.adapter.weight"] = model.risk_field.adapter.weight.detach()
        warnings.warn(
            "Loading LoNG v1 weights for v2 inference. Any planned-foothold residual is "
            "discarded, the terrain-risk adapter starts at zero when enabled, and actions can differ.",
            RuntimeWarning,
            stacklevel=2,
        )
    model.load_state_dict(weights, strict=True)
    model.eval()
    return data, model, spec, camera


def checkpoint_identity(data):
    return {
        "checkpoint_schema": data["schema"],
        "policy_schema": CHECKPOINT,
        "actor_input_version": INPUT_VERSION,
        "legacy_foothold_residual_discarded": (
            data["schema"] == LEGACY_CHECKPOINT
            and any(name.startswith("risk_field.residual.") for name in data["model"])
        ),
    }


def commanded_angle_targets(spec, raw_action):
    residual = np.clip(np.asarray(raw_action, dtype=np.float32), -1., 1.)
    requested = np.asarray(spec.nominal, dtype=np.float32) + np.asarray(spec.action_scale, dtype=np.float32) * residual
    lower, upper = np.asarray(spec.position_limits).T
    return np.clip(requested, lower, upper).astype(np.float32)


def risk_row(risk, i=0):
    if risk is None:
        return None
    visible = risk.visible[i]
    values = risk.probability[i][visible]
    names = ("near_left", "near_right", "ahead_left", "ahead_right")
    return {
        "visible_fraction": float(visible.float().mean()),
        "mean_probability": float(values.mean()) if values.numel() else None,
        "max_probability": float(values.max()) if values.numel() else None,
        "regions": dict(zip(names, risk.regions[i].detach().cpu().tolist())),
    }


class ActorRuntime:
    """Only the deterministic actor, its causal sensor raster, and recurrent memory."""

    def __init__(self, model, spec, camera):
        self.model, self.spec = model, spec
        self.camera = camera
        self.sensor_grid = SensorGrid(camera, spec)
        self.device = model.log_std.device
        self.reset()

    def reset(self):
        self.sensor_grid.reset()
        self.state = self.model.initial_state(1, actor_only=True)

    @torch.no_grad()
    def step(self, raw_sensors):
        prepared = self.sensor_grid.observe(raw_sensors)
        batched = stack([prepared], self.device)
        raw, self.state, risk = self.model.act(batched, self.state)
        return raw[0].clamp(-1., 1.).cpu().numpy(), risk, prepared
