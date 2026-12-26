"""Q1 model provenance, batched sensor preparation, and portable checkpoint loading."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from q1_core import ACTION_SCALE, JOINTS, NOMINAL, SOLE_CENTER, SOLE_POINTS, Camera
from q1_core.prepare import MODEL_REVISION, load_model

from .geometry import RobotSpec
from .model import LoNGQ1
from .sensors import SensorGrid

CHECKPOINT = "long-q1-sensor-ppo-v1"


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
    return LoNGQ1(
        spec, hidden=settings["hidden"], initial_std=settings["initial_std"],
        risk_enabled=settings["risk_weight"] > 0, risk_scale=settings["risk_scale"],
    ).to(device)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema") != CHECKPOINT or data.get("model_revision") != MODEL_REVISION:
        raise ValueError("checkpoint must use the Q1 LoNG sensor schema and pinned Q1 V3 model")
    spec = RobotSpec(**data["geometry"])
    camera = Camera(**data["camera"])
    model = make_model(spec, data["settings"], device)
    model.load_state_dict(data["model"], strict=True)
    model.eval()
    return data, model, spec, camera


def commanded_angle_targets(spec, raw_action):
    residual = np.clip(np.asarray(raw_action, dtype=np.float32), -1., 1.)
    requested = np.asarray(spec.nominal, dtype=np.float32) + np.asarray(spec.action_scale, dtype=np.float32) * residual
    lower, upper = np.asarray(spec.position_limits).T
    return np.clip(requested, lower, upper).astype(np.float32)


def plan_row(plan, i=0):
    return {
        "valid": plan.valid[i].detach().cpu().tolist(),
        "sole_target_m": plan.target[i].detach().cpu().tolist(),
        "sole_yaw_rad": plan.yaw[i].detach().cpu().tolist(),
        "ik_joint_rad": plan.joints[i].detach().cpu().tolist(),
        "area_weighted_risk": plan.risk[i, :, 0].detach().cpu().tolist(),
        "local_support_path_m": plan.path[i].detach().cpu().tolist(),
        "first_foot": ("left", "right")[int(plan.first[i])],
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
        raw, self.state, plan = self.model.act(batched, self.state)
        return raw[0].clamp(-1., 1.).cpu().numpy(), plan, prepared
