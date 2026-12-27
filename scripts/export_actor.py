"""Export a sensor-only LoNG toy actor and verify independent recurrent feedback.

Run from the checkout with python -m scripts.export_actor --checkpoint latest.pt
--output actor.onnx. The host provides the projected head grid, proprioception,
local goal, phase features and ToF timing at 50 Hz. Locked actors also take
odom_pose [1,3] (estimated x,y,yaw), spatial actors additionally foothold_map
[1,4,25,2] (height, confidence). Initialize sru to zero and feed next_sru
back each tick. It holds h and c [2,1,H], expanded to [3,1,H] for locked
and spatial actors. The 12-D mean is unclipped. Perception preprocessing,
actuator limits and PD are external.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from torch import nn

from long_t1.isaac.task import goal_features
from long_t1.lock import LOCK_WIDTH
from long_t1.phase import PhaseClock, PhaseConfig
from long_t1.run import RISK_SCHEMA, make_model

OBS = ("grid", "proprio", "goal", "phase", "timing")
EXTRA = {"free": (), "locked": ("odom_pose",), "spatial": ("odom_pose", "foothold_map")}
OUTPUTS = ("action", "next_sru")
LIMIT = 15_000_000


class Actor(nn.Module):
    def __init__(self, model, control):
        super().__init__()
        self.model = model
        self.inputs = OBS + EXTRA[control] + ("sru",)

    def forward(self, *inputs):
        obs = dict(zip(self.inputs[:-1], inputs[:-1], strict=True))
        return self.model.act(obs, inputs[-1])


def _load(checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if cfg.get("leg_trial") == "precision":
        raise ValueError("The V19 random-command diagnostic is not an autonomous actor")
    if "pff" in cfg:
        raise ValueError("PFF has separate state and inputs. Use scripts.export_pff.")
    if "toy" not in cfg or cfg.get("actor_schema") != "t1-odo-z-v1":
        raise ValueError("Expected a sensor-only t1-odo-z-v1 toy checkpoint")
    if cfg.get("foothold_control", "free") not in EXTRA:
        raise ValueError("Unsupported foothold control mode")
    isaac, camera = cfg["isaac"], cfg["camera"]
    if (
        isaac["depth_mode"] != "axial"
        or isaac["camera_name"] != "tof_main"
        or (camera["width"], camera["height"]) != (288, 190)
        or cfg["phase"]["sync_gain"]
    ):
        raise ValueError(
            "Expected 288x190 axial tof_main and a sensor-only phase clock"
        )
    if "placement" not in cfg and cfg.get("risk_schema") != RISK_SCHEMA:
        raise ValueError(
            "Legacy pooled risk checkpoints require their own export contract"
        )
    scale = cfg["robot"]["action_scale"]
    if len(scale) != 3 or not all(math.isfinite(v) and v > 0 for v in scale):
        raise ValueError("Expected three positive finite leg action scales")
    model = make_model(cfg, "cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite checkpoint parameters")
    return model.eval(), cfg


def _observations(cfg, ticks):
    """Use a real reset, two stops and restarts, and a 10 Hz synthetic head grid."""
    clock = PhaseClock(1, PhaseConfig(**cfg["phase"]))
    clock.reset(phase=cfg["robot"]["initial_phase"])
    rng = torch.Generator().manual_seed(4100)
    mode = cfg.get("foothold_control", "free")
    for t in range(ticks):
        if t % 5 == 0:
            visible = (torch.rand((1, 1, 40, 30), generator=rng) > 0.55).float()
            height = 0.065 * torch.rand(visible.shape, generator=rng) * visible
            grid = torch.cat((height, visible), dim=1)
        proprio = torch.randn((1, 47), generator=rng) * 0.08
        proprio[0, 8] = -1.0
        proprio[0, 0] += 0.2
        goal = goal_features(
            torch.tensor([[3.27 - 0.004 * t, 0.1]]), torch.tensor([0.08])
        )
        timing = torch.tensor([[0.02 * (t % 5), float(t % 5 == 0)]])
        obs = (grid, proprio, goal, clock.observe().features, timing)
        if mode != "free":
            pose = torch.tensor([[0.004 * t, 0.02 * math.sin(t * 0.02), 0.001 * t]])
            obs += (pose,)
        if mode == "spatial":
            field = torch.rand((1, 4, 25, 2), generator=rng)
            field[..., 0] *= 0.065
            obs += (field,)
        yield obs
        clock.step(not (35 <= t < 62 or 96 <= t < 117))


def _verify(graph, actor, cfg, state, ticks):
    import numpy as np
    from onnx.reference import ReferenceEvaluator

    session = ReferenceEvaluator(graph)
    if (
        tuple(session.input_names) != actor.inputs
        or tuple(session.output_names) != OUTPUTS
    ):
        raise RuntimeError("Unexpected ONNX actor signature")
    feedback = state.numpy()
    errors = dict.fromkeys(OUTPUTS, 0.0)
    stopped = noncentral = 0
    for t, obs in enumerate(_observations(cfg, ticks)):
        rest = bool((obs[3] == 0).all())
        stopped += int(rest)
        ref = actor(*obs, state)
        feeds = tuple(item.numpy() for item in obs) + (feedback,)
        actual = session.run(None, dict(zip(actor.inputs, feeds, strict=True)))
        for key, expected, result in zip(OUTPUTS, ref, actual, strict=True):
            if expected.shape != result.shape or result.dtype != np.float32:
                raise RuntimeError(f"Tick {t} invalid shape or dtype for {key}")
            error = float(np.max(np.abs(expected.numpy() - result)))
            if not math.isfinite(error) or error > 1e-4:
                raise RuntimeError(f"Tick {t} {key} parity error {error}")
            errors[key] = max(errors[key], error)
        state, feedback = ref[1], actual[1]
        if actor.model.locked:
            route = feedback[-1, 0, :LOCK_WIDTH].reshape(4, -1)
            if rest and route.any():
                raise RuntimeError(f"Tick {t} retains a swing lock at zero activity")
            noncentral += int(((route[:, 1] != 12) & (route[:, 2] > 0)).any())
    stats = {"ticks": ticks, "zero_phase_ticks": stopped, "max_abs_error": errors}
    if actor.model.locked:
        stats["noncentral_lock_ticks"] = noncentral
    return stats


@torch.no_grad()
def export_actor(checkpoint, destination, ticks=128):
    """Publish a single FP32 file only after schema, size and feedback checks."""
    import onnx

    destination = Path(destination)
    if ticks < 128 or destination.suffix.lower() != ".onnx":
        raise ValueError("Expected at least 128 ticks and a .onnx destination")
    if destination.exists():
        raise FileExistsError(destination)
    model, cfg = _load(checkpoint)
    actor = Actor(model, cfg.get("foothold_control", "free")).eval()
    state = model.initial_actor_state(1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "actor.onnx"
        torch.onnx.export(
            actor,
            next(_observations(cfg, 1)) + (state,),
            path,
            input_names=list(actor.inputs),
            output_names=list(OUTPUTS),
            dynamo=False,
            opset_version=18,
            external_data=False,
        )
        graph = onnx.load(path, load_external_data=False)
        if any(
            t.data_location == onnx.TensorProto.EXTERNAL
            for t in graph.graph.initializer
        ):
            raise ValueError("External weights are forbidden")
        onnx.checker.check_model(graph)
        size = path.stat().st_size
        if size >= LIMIT:
            raise ValueError(f"{size} bytes violates the strict <15 MB limit")
        metrics = _verify(graph, actor, cfg, state, ticks)
        destination.hardlink_to(path)
    return {
        "bytes": size,
        "inputs": actor.inputs,
        "sru_shape": list(state.shape),
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            export_actor(args.checkpoint, args.output, args.ticks), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
