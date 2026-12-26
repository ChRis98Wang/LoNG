"""Export a trained T1 PFF-Lite actor and validate CPU state feedback before publishing.

Run from the repository root: python -m scripts.export_pff --checkpoint latest.pt
--output actor.onnx. Inputs are float32, batch 1: grid [1,2,40,30] (height,
valid), proprio [1,47], goal [1,5], phase [1,8], timing [1,2] (age in seconds,
fresh-frame flag), sru [2,1,448]. Initialize both SRU rows to zero
and feed next_sru back every 20 ms, resetting on episode boundaries.
Action is the 12-D policy mean before clamp, PD scaling or actuator safeguards.
The 150 logits represent swing including landing (4x25), then rear rolling (2x25).
"""

import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn

from long_t1.pff import HIDDEN, PFF
from long_t1.run import validate_pff

INPUTS = ("grid", "proprio", "goal", "phase", "timing", "sru")
OUTPUTS = ("action", "next_sru", "logits")
LIMIT = 15_000_000


class Actor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, grid, proprio, goal, phase, timing, sru):
        obs = {
            "grid": grid,
            "proprio": proprio,
            "goal": goal,
            "phase": phase,
            "timing": timing,
        }
        done = sru.new_zeros((1, 1), dtype=torch.bool)
        mean, state, _, _, _, logits = self.model._actor(obs, sru, done)
        return mean[0], state, logits[0]


def _example(tick, rng):
    return (
        torch.randn(1, 2, 40, 30, generator=rng) * 0.05,
        torch.randn(1, 47, generator=rng) * 0.1,
        torch.tensor([[0.9, -0.1, 0.7, 1.0, 0.0]]),
        torch.randn(1, 8, generator=rng),
        torch.tensor([[0.02 * (tick % 5), float(tick % 5 == 0)]]),
    )


@torch.no_grad()
def export_actor(model, destination, ticks=1100):
    """Validate a temporary artifact. Keep the destination absent on failure."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    destination = Path(destination)
    if ticks <= 0 or destination.suffix.lower() != ".onnx":
        raise ValueError("Expected positive --ticks and a .onnx destination")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    actor = Actor(model.cpu().eval())
    rng = torch.Generator().manual_seed(2026)
    state = (torch.zeros(2, 1, HIDDEN),)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        path = Path(directory) / "candidate.onnx"
        torch.onnx.export(
            actor,
            _example(0, rng) + state,
            path,
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            dynamo=False,
            opset_version=18,
            external_data=False,
        )
        size = path.stat().st_size
        if size >= LIMIT:
            raise ValueError(
                f"Single-file ONNX at {size} bytes exceeds the strict <15 MB limit"
            )
        graph = onnx.load(path, load_external_data=False)
        if any(
            t.data_location == onnx.TensorProto.EXTERNAL
            for t in graph.graph.initializer
        ):
            raise ValueError("External weights are forbidden")
        onnx.checker.check_model(graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        if [item.name for item in session.get_inputs()] != list(INPUTS):
            raise RuntimeError("Actor input signature changed")
        feedback = tuple(t.numpy() for t in state)
        errors = np.zeros(len(OUTPUTS))
        for t in range(ticks):
            obs = _example(t, rng)
            reference = actor(*obs, *state)
            inputs = tuple(o.numpy() for o in obs) + feedback
            actual = session.run(None, dict(zip(INPUTS, inputs, strict=True)))
            for i, (u, v) in enumerate(zip(reference, actual, strict=True)):
                err = np.max(np.abs(u.numpy() - v))
                if not np.isfinite(err) or err > 1e-4:
                    raise RuntimeError(f"Tick {t} {OUTPUTS[i]} parity error: {err}")
                errors[i] = max(errors[i], err)
            state = reference[1:2]
            feedback = tuple(actual[1:2])
        # Atomic hard link rejects a concurrent writer instead of overwriting it.
        destination.hardlink_to(path)
    return size, errors.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=1100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    validate_pff(ckpt["config"])
    model = PFF()
    model.load_state_dict(ckpt["model"], strict=True)
    size, errors = export_actor(model, args.output, args.ticks)
    print(
        "bytes",
        size,
        "ticks",
        args.ticks,
        "max_abs_error",
        dict(zip(OUTPUTS, errors, strict=True)),
    )


if __name__ == "__main__":
    main()
