"""One LoNG memory, one candidate field, one conditioned action head.

The first 100 logits already cover swing and landing. The last 50 cover
the two rear wheels from touchdown through their nominal support segment.
All inputs and recurrent state are the standard LoNG actor's.
"""

import torch
from torch import nn

from .model import LoNG
from .placement import SPAN, Lattice

HIDDEN = 448
PFF_CONFIG = {"schema": "t1-pff-lite-v1"}


class PFF(LoNG):
    """Reuse LoNG's rollout, mirrored recurrence, PPO unroll and critics."""

    condition_dim = 12  # four (weighted dx, weighted dy, confidence) triples
    pff_lite = True

    def __init__(self, initial_std=0.35):
        super().__init__(hidden=HIDDEN, initial_std=initial_std)
        self.field = nn.Linear(HIDDEN, 150)
        self.grid = Lattice()

    def select(self, logits):
        swing, roll = logits.detach().sigmoid().split((100, 50), -1)
        swing = swing.unflatten(-1, (4, 25))
        rear = torch.maximum(swing[..., 2:, :], roll.unflatten(-1, (2, 25)))
        risk = torch.cat((swing[..., :2, :], rear), -2)
        cost = (risk + 0.08 * self.grid.cost).masked_fill(risk >= 0.35, 2.0)
        index = cost.argmin(-1)
        chosen = risk.gather(-1, index[..., None]).squeeze(-1)
        confidence = ((0.35 - chosen) / 0.25).clamp(0, 1)
        return self.grid.offsets[index], confidence, index

    def _actions(self, y, obs, placement_trace):
        logits = self.field(y)
        xy, confidence, index = self.select(logits)
        if placement_trace is not None:
            # One decision per foot. The scorer sees the exact policy proposal.
            placement_trace.record(self.grid, obs, xy[0], confidence[0], index[0])
        weight = confidence[..., None]
        command = torch.cat((xy * weight / SPAN, weight), -1).flatten(-2)
        return self.policy_head(torch.cat((y, command), -1)), logits
