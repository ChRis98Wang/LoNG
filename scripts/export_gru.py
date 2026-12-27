"""Export one 50 Hz FP32 residual odometer step alongside an existing ONNX actor.

Run after scripts.export_actor, using the same checkpoint for both graphs:
python -m scripts.export_gru --checkpoint latest.pt --actor actor.onnx --output odom.onnx

The host concatenates 44 scaled sensor values, four stance weights and the
analytic body-frame SE(2) increment into features [1,51]. Start hidden [1,1,128]
at zero, feeding next_hidden back each valid tick and clearing it on reset.
The output residual [1,3] is in metres, metres and radians. The host applies
the saved gain once, outside ONNX, before integration:
    corrected_step = analytic_step + gain * residual
The XY increment uses the previous yaw frame. Skip inactive reset ticks and
clear hidden on them, matching long_t1.odom_runtime.OdomRuntime.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from torch import nn

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.odom_runtime import SCHEMA
from scripts.export_actor import EXTRA, LIMIT, OBS
from scripts.export_actor import OUTPUTS as ACTOR_OUTPUTS

INPUTS = ("features", "hidden")
OUTPUTS = ("residual", "next_hidden")


class OdomStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, hidden):
        return self.model.step(features, hidden)


def _single_file(path):
    """Check even tensors in Constant attributes before any external data read."""
    import onnx

    graph = onnx.load(path, load_external_data=False)

    def check(message):
        if isinstance(message, onnx.TensorProto):
            if (
                message.data_location == onnx.TensorProto.EXTERNAL
                or message.external_data
            ):
                raise ValueError(f"External weights are forbidden in {path.name}")
            if message.data_type in (
                onnx.TensorProto.FLOAT16,
                onnx.TensorProto.BFLOAT16,
                onnx.TensorProto.DOUBLE,
            ):
                raise ValueError(f"Expected FP32 weights in {path.name}")
            return
        for field, value in message.ListFields():
            if field.message_type is not None:
                if hasattr(value, "ListFields"):
                    check(value)
                else:
                    for child in value:
                        check(child)

    check(graph)
    if any(
        v.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
        for v in (*graph.graph.input, *graph.graph.output)
    ):
        raise ValueError(f"Expected FP32 inputs and outputs in {path.name}")
    onnx.checker.check_model(graph)
    return graph


def _load(checkpoint):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    try:
        gain = float(data["config"]["gru_odom"]["gain"])
        weights = data["gru_odom"]["model"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Expected a GRU odometry checkpoint with gain and model"
        ) from exc
    if data["config"]["gru_odom"].get("schema") != SCHEMA:
        raise ValueError("Unknown GRU odometry schema")
    if not 0.0 <= gain <= 1.0:
        raise ValueError("Expected a finite host gain in [0, 1]")
    model = ResidualOdomGRU().float()
    model.load_state_dict(weights, strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite GRU checkpoint parameters")
    return OdomStep(model).eval(), gain, data["config"].get("foothold_control", "free")


def _verify(graph, step, ticks):
    """Maintain separate recurrent feedback for PyTorch and the ONNX reference."""
    import numpy as np
    from onnx.reference import ReferenceEvaluator

    session = ReferenceEvaluator(graph)
    if tuple(session.input_names) != INPUTS or tuple(session.output_names) != OUTPUTS:
        raise RuntimeError("Unexpected ONNX odometry signature")
    rng = torch.Generator().manual_seed(2091)
    errors = dict.fromkeys(OUTPUTS, 0.0)
    resets = 0
    for t in range(ticks):
        if t in (0, 41, 97):
            state = step.model.initial_state(1)
            feedback = state.numpy().copy()
            resets += 1
        features = torch.randn(1, 51, generator=rng) * 0.1
        features[:, 5] = -1.0
        features[:, 44:48] = torch.rand((1, 4), generator=rng)
        features[:, -3:] *= 0.05
        if t % 17 == 0:
            features.zero_()
        reference = step(features, state)
        actual = session.run(None, {"features": features.numpy(), "hidden": feedback})
        for key, expected, out in zip(OUTPUTS, reference, actual, strict=True):
            if out.shape != expected.shape or out.dtype != np.float32:
                raise RuntimeError(f"Tick {t} invalid shape or dtype for {key}")
            error = float(np.max(np.abs(expected.numpy() - out)))
            if not math.isfinite(error) or error > 1e-4:
                raise RuntimeError(f"Tick {t} {key} parity error {error}")
            errors[key] = max(errors[key], error)
        state, feedback = reference[1], actual[1]
    return {"ticks": ticks, "resets": resets, "max_abs_error": errors}


@torch.no_grad()
def export_gru(checkpoint, destination, actor, ticks=128):
    """Publish only after checking the actor, pair size and stateful numerical parity."""
    destination, actor = Path(destination), Path(actor)
    if ticks < 128 or any(
        path.suffix.lower() != ".onnx" for path in (actor, destination)
    ):
        raise ValueError("Expected at least 128 ticks and two .onnx file paths")
    if destination.exists():
        raise FileExistsError(destination)
    actor_size = actor.stat().st_size
    if actor_size >= LIMIT:
        raise ValueError("Actor exceeds the strict combined <15 MB limit")
    step, gain, mode = _load(checkpoint)
    actor_graph = _single_file(actor).graph
    if (
        mode not in EXTRA
        or tuple(v.name for v in actor_graph.input) != OBS + EXTRA[mode] + ("sru",)
        or tuple(v.name for v in actor_graph.output) != ACTOR_OUTPUTS
    ):
        raise ValueError("Actor ONNX interface does not match checkpoint control mode")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "odom.onnx"
        torch.onnx.export(
            step,
            (torch.zeros(1, 51), step.model.initial_state(1)),
            path,
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            dynamo=False,
            opset_version=18,
            external_data=False,
        )
        size = path.stat().st_size
        combined = size + actor_size
        if combined >= LIMIT:
            raise ValueError(
                f"{combined} bytes violates the strict combined <15 MB limit"
            )
        graph = _single_file(path)
        stats = _verify(graph, step, ticks)
        destination.hardlink_to(path)
    return {
        "bytes": size,
        "actor_bytes": actor_size,
        "combined_bytes": combined,
        "gain": gain,
        "gain_applied_by": "host",
        "inputs": INPUTS,
        "outputs": OUTPUTS,
        **stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            export_gru(args.checkpoint, args.output, args.actor, args.ticks),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
