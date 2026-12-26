import os
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from forget_me_not.t1.policy import T1Policy

torch.set_num_threads(1)
torch.manual_seed(7)


class Both(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, p, c, d, f, s):
        y, s1, _ = self.model.act(p, c, d, f, s, fresh_ids=[0])
        z, s0, _ = self.model.act(p, c, d, f, s, fresh_ids=[])
        return torch.where(f[:, None], y, z), torch.where(f[:, None], s1, s0)


torch.manual_seed(7)
with torch.no_grad(), TemporaryDirectory() as tmp:
    for profile in ["small", "paper"]:
        m = T1Policy(profile, "waypoint", "tof_v25").eval()
        a = Both(m).eval()
        b = 1
        s = m.initial(b)
        x = torch.randn(b, 44)
        c = torch.randn(b, m.command_dim)
        d = torch.rand(b, 42, 72) + 0.5
        input_names = ["proprio", "command", "depth", "fresh", "state"]
        path = os.path.join(tmp, profile + ".onnx")
        torch.onnx.export(
            a,
            (x, c, d, torch.tensor([True]), s),
            path,
            input_names=input_names,
            output_names=["mean", "next_state"],
            dynamo=False,
            opset_version=18,
            external_data=False,
        )
        print(profile, os.path.getsize(path))
        onnx.checker.check_model(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        ortm = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        ma = ms = 0
        for i in range(220):
            fresh = torch.tensor([i % 5 == 0])
            x = torch.randn_like(x)
            d = torch.rand_like(d) * 4 + 0.5
            y, sy, _ = m.act(x, c, d, fresh, s)
            o, so = ortm.run(None, dict(zip(input_names, [v.numpy() for v in (x, c, d, fresh, s)])))
            ma = max(ma, np.max(abs(o - y.numpy())))
            ms = max(ms, np.max(abs(so - sy.numpy())))
            s = sy
        print("maxima", ma, ms)
