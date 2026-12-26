"""T1 combined actor size probe, single step FP32. Not a trained controller."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    ForgetMeNotMemory,
)
from forget_me_not.t1.policy import actor_config
from long_t1.model import GridEncoder, SRUCell, head
from long_t1.placement import SPAN, Lattice
from torch import nn

from base import export_check, obs

LIMIT = 15_000_000


class Memory(ForgetMeNotMemory):
    """Use the FMN memory core only. Accept an external *estimated* proprioceptive odometry increment."""

    def __init__(self, width, dim, recent, long):
        nn.Module.__init__(self)
        cfg = actor_config("small")
        cfg.txl_d_model = dim
        cfg.txl_dim_feedforward = dim * 2
        cfg.txl_nhead = 4
        cfg.txl_num_layers = 2
        cfg.txl_recent_entries = recent
        cfg.txl_memory_length = recent + long
        cfg.txl_pose_step_term = "estimated_step"
        cfg.obs_encoding_dim = width
        self.module_config_dict = cfg
        self.register_buffer("pose_step_indices", torch.arange(3), persistent=False)
        self._build_memory_backbone(cfg)
        self.init_backbone_parameters()

    def forward(self, token, state, step, fresh):
        # Only commit a new token on a valid fresh frame. No-frame ticks still advance poses.
        i = self.cache_state_dim + self.memory_dim
        counter = fresh[:, None].to(state.dtype) * self.frame_stride
        active = torch.cat([state[:, :i], counter, state[:, i + 1 :]], 1)
        self._pose_step = self.pose_step_input(step)
        readout, new = self._backbone_step(token, active[None])
        self._pose_step = None
        return readout, new[0]


class Hybrid(nn.Module):
    def __init__(self, h=448, d=128, recent=64, long=136):
        super().__init__()
        self.h = h
        self.encoder = GridEncoder(2, h // 2)
        self.memory = Memory(h // 2 + 62, d, recent, long)
        self.fuse = nn.Linear(self.memory.memory_dim, h // 2, bias=False)
        self.cell = SRUCell(h // 2 + 62, h)
        self.field = nn.Linear(h, 250)
        self.grid = Lattice()
        self.policy = head([h + 12, h, h // 2, h // 4, 12])

    def forward(self, grid, proprio, goal, phase, timing, step, sru, bank):
        vision, _ = self.encoder(grid)
        x = torch.cat([proprio, goal, phase, timing], dim=-1)
        read, next_bank = self.memory(torch.cat([x, vision], -1), bank, step, timing[:, 1] > 0.5)
        y, (h, c) = self.cell(torch.cat([x, vision + self.fuse(read)], -1), (sru[0], sru[1]))
        logits = self.field(y)
        land, path, roll = logits.detach().sigmoid().split([100, 100, 50], -1)
        # Heuristic candidate ranking, NOT a calibrated probability of the union.
        r = torch.maximum(land, path).reshape(-1, 4, 25)
        risk = torch.cat([r[:, :2], torch.maximum(r[:, 2:], roll.reshape(-1, 2, 25))], 1)
        score = torch.where(risk < 0.35, risk + 0.08 * self.grid.cost, torch.full_like(risk, 2.0))
        idx = score.argmin(-1)
        selected = torch.gather(risk, 2, idx[..., None])
        gate = ((0.35 - selected) / 0.25).clamp(0, 1)
        xy = self.grid.offsets[idx] / SPAN
        command = torch.cat([xy * gate, gate], -1).flatten(1)
        action = self.policy(torch.cat([y, command], -1))
        return action, torch.stack([h, c]), next_bank, logits


def inputs(t):
    x = obs(t)
    return (*x, torch.tensor([[0.004, 0.0002, 0.0003]]))


@torch.no_grad()
def probe(h, d, near, far, ticks, out):
    torch.manual_seed(2026)
    mod = Hybrid(h, d, near, far).eval()
    # Test non-zero learned parameters rather than allowing identical zero tensors to alias.
    for p in mod.parameters():
        if p.ndim >= 2 and not torch.count_nonzero(p):
            p.normal_(0, 0.004)
    mod.field.bias.normal_(-1.0, 0.75)
    sru = torch.zeros(2, 1, h)
    bank = torch.zeros(1, mod.memory.state_dim)
    names = ["grid", "proprio", "goal", "phase", "timing", "estimated_step", "sru", "bank"]
    outputs = ["action", "next_sru", "next_bank", "logits"]
    path = out / f"probe_{h}_{d}_{near}_{far}.onnx"
    sess = export_check(mod, inputs(0) + (sru, bank), names, outputs, path, strict=False)
    n = path.stat().st_size
    print(
        "sru+bank state bytes",
        4 * (sru.numel() + bank.numel()),
        "trainable",
        sum(p.numel() for p in mod.parameters()),
    )
    if n >= LIMIT:
        path.unlink()
        print("OVER BUDGET, deleted")
        return False
    s2, b2 = sru.numpy(), bank.numpy()
    errs = np.zeros(4)
    for i in range(ticks):
        x = inputs(i)
        action, sru, bank, logits = mod(*x, sru, bank)
        a2, s2, b2, z2 = sess.run(None, dict(zip(names, [v.numpy() for v in x] + [s2, b2])))
        diff = [
            np.max(np.abs(u.numpy() - v))
            for u, v in zip((action, sru, bank, logits), (a2, s2, b2, z2))
        ]
        errs = np.maximum(errs, diff)
        j = mod.memory.cache_state_dim - mod.memory.memory_length
        flags = bank[0, j : j + near + far]
        assert int(flags.sum()) == min(near + far, i // 5 + 1)
        assert np.array_equal(flags.numpy(), b2[0, j : j + near + far])
    print("ticks", ticks, "max abs errors actions, sru, bank, logits", errs, flush=True)
    assert np.isfinite(errs).all() and errs.max() < 1e-4
    return True


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--ticks", type=int, default=350)
    p.add_argument(
        "--shape", type=int, nargs=4, action="append", metavar=("H", "D", "RECENT", "LONG")
    )
    a = p.parse_args()
    if a.ticks < 1:
        p.error("ticks must be positive")
    ok = True
    with tempfile.TemporaryDirectory() as directory:
        for shape in a.shape or [[448, 128, 64, 136], [448, 128, 64, 64]]:
            ok = probe(*shape, a.ticks, Path(directory)) and ok
    if not ok:
        raise SystemExit("One or more candidates exceeded the byte budget")
