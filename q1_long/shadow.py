"""Predict Q1 residuals offline from a read-only 50 Hz sensor recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from q1_core import ACTOR_SHAPES

from .runtime import ActorRuntime, checkpoint_identity, commanded_angle_targets, load_checkpoint, risk_row


class Shadow(ActorRuntime):
    def __init__(self, model, spec, camera, *, identity):
        super().__init__(model, spec, camera)
        self.identity = identity

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        data, model, spec, camera = load_checkpoint(checkpoint, device)
        return cls(model, spec, camera, identity=checkpoint_identity(data))

    def predict(self, sensors):
        """Return a prediction using the same raw sensor dictionary as train and evaluation."""
        action, risk, observed = self.step(sensors)
        return {
            **self.identity,
            "action": action.tolist(),
            "joint_target_rad": commanded_angle_targets(self.spec, action).tolist(),
            "terrain_risk": risk_row(risk),
            "mapped_fraction": float(observed["grid"][1].mean()),
        }


def replay(shadow, recording, write, *, stop_after=None):
    with np.load(recording, allow_pickle=False) as data:
        if set(data.files) not in (set(ACTOR_SHAPES), set(ACTOR_SHAPES) | {"reset"}):
            raise ValueError("recording must contain only actor sensor arrays and an optional reset mask")
        arrays = {name: data[name] for name in ACTOR_SHAPES}
        shape = arrays["age"].shape
        if len(shape) != 2 or shape[1] != 1 or shape[0] == 0:
            raise ValueError("recording must have at least one sensor row")
        size = shape[0]
        if any(arr.ndim == 0 or arr.shape[0] != size for arr in arrays.values()):
            raise ValueError("all sensor arrays must have the same leading time axis")
        resets = data["reset"] if "reset" in data.files else np.arange(size) == 0
        if resets.shape != (size,) or resets.dtype != np.bool_ or not resets[0]:
            raise ValueError("reset must be a boolean vector that starts a new segment on row zero")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop-after must be positive")
    count = size if stop_after is None else min(size, stop_after)
    for row in range(count):
        if resets[row]:
            shadow.reset()
        prediction = shadow.predict({key: values[row] for key, values in arrays.items()})
        write(dict(tick=row, reset=bool(resets[row]), **prediction))
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="raw sensor NPZ at 50 Hz")
    parser.add_argument("--out", type=Path, required=True, help="JSON Lines with predicted actions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    shadow = Shadow.load(args.checkpoint, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        count = replay(
            shadow, args.input, lambda row: stream.write(json.dumps(row, allow_nan=False) + "\n"),
            stop_after=args.stop_after,
        )
    print(f"predictions={count} output={args.out}")
    return count


if __name__ == "__main__":
    main()
