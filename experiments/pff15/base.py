"""Measure the T1 actor graph only. Use --method task in the Task FMN checkout."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from long_t1.model import LoNG
from torch import nn


class Actor(nn.Module):
    def __init__(self, mode):
        super().__init__()
        kw = (
            {}
            if mode == "task"
            else ({"use_risk_field": True} if mode == "risk" else {"placement_method": mode})
        )
        self.m = LoNG(hidden=512, **kw)
        # Keep trainable paths live even with the near-zero initializers.
        with torch.no_grad():
            if mode == "risk":
                self.m.risk_field.residual.weight.normal_(0, 0.02)
            elif mode in ("probability", "swing", "clearance"):
                self.m.placement.predict.bias.normal_(-1.3, 1)

    def forward(self, grid, proprio, goal, phase, timing, state):
        return self.m.act(
            {"grid": grid, "proprio": proprio, "goal": goal, "phase": phase, "timing": timing},
            state,
        )


def export_check(model, args, names, outs, path, strict=True):
    model.eval()
    torch.onnx.export(
        model,
        args,
        str(path),
        input_names=names,
        output_names=outs,
        dynamo=False,
        opset_version=18,
        external_data=False,
    )
    g = onnx.load(str(path), load_external_data=False)
    assert all(t.data_location != onnx.TensorProto.EXTERNAL for t in g.graph.initializer)
    onnx.checker.check_model(g)
    n = path.stat().st_size
    print(path, n, "bytes", len(g.graph.node), "nodes", flush=True)
    if strict and n >= 15_000_000:
        raise ValueError(f"{n} bytes exceeds single file budget")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == names
    return sess


def obs(i):
    ph = torch.arange(4).reshape(1, -1) * 3.14 + i * 0.205
    return (
        torch.randn(1, 2, 40, 30),
        torch.randn(1, 47) * 0.1,
        torch.randn(1, 5),
        torch.stack((ph.sin(), ph.cos()), dim=-1).flatten(1),
        torch.tensor([[0.02 * (i % 5), float(i % 5 == 0)]]),
    )


def check_base(mode, folder):
    torch.manual_seed(2026)
    model = Actor(mode).eval()
    ns = ["grid", "proprio", "goal", "phase", "timing", "state"]
    state = torch.zeros(2, 1, 512)
    sess = export_check(
        model, obs(0) + (state,), ns, ["action", "next_state"], folder / (mode + ".onnx")
    )
    state2 = state.numpy()
    err = 0
    with torch.no_grad():
        for i in range(50):
            args = obs(i)
            act, state = model(*args, state)
            a2, state2 = sess.run(None, dict(zip(ns, [t.numpy() for t in args] + [state2])))
            err = max(err, float(abs(act.numpy() - a2).max()))
            np.testing.assert_allclose(state.numpy(), state2, atol=2e-5, rtol=2e-5)
    print("action max error", err)
    assert err < 2e-5


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--method", nargs="+", default=["task", "probability", "swing", "risk"])
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for m in args.method:
            check_base(m, Path(tmp))
