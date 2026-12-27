"""Four alternative actor heads for short-range T1 toy avoidance.

All coordinates here are horizontal, in metres in the current yaw frame.
Only auxiliary_loss and reference_index consume privileged training labels.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .angles import safe_atan2
from .geometry_mask import frame_mean
from .isaac.world import specification
from .odometry import foot_centres

METHODS = ("probability", "clearance", "swing", "direct")
SCHEMA = "toy-placement-v1"
SPAN = 0.06
MAX_GAP = 0.08
N_GRID = 25


class Lattice(nn.Module):
    """Identical candidate convention in the simulator and the actor."""

    def __init__(self):
        super().__init__()
        axis = torch.linspace(-SPAN, SPAN, 5)
        offsets = torch.cartesian_prod(axis, axis)
        home = torch.tensor(specification()[1], dtype=torch.float32)
        self.register_buffer("neutral", foot_centres(home)[0, :, :2], persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("cost", offsets.square().sum(-1) / SPAN**2, persistent=False)

    def forward(self, proprio: Tensor, goal: Tensor) -> Tensor:
        # A short velocity lead plus a small goal bias. No true body velocity.
        advance = (0.15 * proprio[..., :2] + 0.02 * goal[..., :2]).clamp(-0.06, 0.06)
        return self.neutral[:, None, :] + advance[..., None, None, :] + self.offsets

    def reference_index(self, labels):
        """One common endpoint reference; never average across disjoint gaps."""
        safe = (labels[..., 0] <= 0.10) & (labels[..., 1] >= 0.01)
        # Prefer the closest point with sufficient clearance. Do not seek an
        # arbitrarily wide margin when the nominal step is already good.
        shortfall = (0.025 - labels[..., 1]).clamp_min(0) / 0.025
        cost = self.cost + 0.6 * shortfall
        return cost.masked_fill(~safe, torch.inf).argmin(-1), safe.any(-1)


def _home_inverse(scale):
    """Damped local inverse at the USD home pose. No online IK or teacher."""
    q = torch.tensor(specification()[1], dtype=torch.float64)
    shift = 1e-5 * torch.eye(3, dtype=q.dtype).repeat(1, 4)
    j = ((foot_centres(q + shift) - foot_centres(q - shift)) / 2e-5).permute(1, 2, 0)
    jt = j.transpose(-1, -2)
    inverse = torch.linalg.solve(jt @ j + 0.025**2 * torch.eye(3), jt)
    return (inverse[:, :, :2] / q.new_tensor(scale)[None, :, None]).float()


def swing_gate(phase):
    """Smoothly apply corrections in swing and taper through early support."""
    sine, cosine = phase.unflatten(-1, (4, 2)).unbind(-1)
    activity = torch.sqrt(sine.square() + cosine.square()).clamp_max(1)
    p = (safe_atan2(sine, cosine) / math.tau).remainder(1)
    ramp = torch.where(p < 0.15, 1 - p / 0.15, (p - 0.60) / 0.25).clamp(0, 1)
    return activity * ramp.square() * (3 - 2 * ramp)


class PlacementHead(nn.Module):
    """Predict per-leg scores or continuous XY using the recurrent feature."""

    def __init__(self, hidden, method, scale):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown foothold method {method!r}")
        self.method = method
        self.grid = Lattice()
        count = {"direct": 3, "swing": 2 * N_GRID}.get(method, N_GRID)
        self.predict = nn.Linear(hidden, 4 * count)
        # Start close to neutral with little influence from an untrained head.
        nn.init.normal_(self.predict.weight, std=0.002)
        nn.init.zeros_(self.predict.bias)
        self.register_buffer("inverse", _home_inverse(scale), persistent=False)
        # Local XY -> local 3 joints. No bias, so an abstention has zero effect.
        self.adjust = nn.Parameter(torch.zeros(4, 3, 2))

    def select(self, raw):
        """Return an XY correction, confidence gate and selected grid index."""
        if self.method == "direct":
            offset = SPAN * raw[..., :2].tanh()
            gate = ((raw[..., 2].sigmoid() - 0.5) / 0.35).clamp(0, 1)
            return offset, gate, None
        if self.method == "clearance":
            margin = MAX_GAP * raw.tanh()
            score = ((0.025 - margin) / 0.025).clamp_min(0) + 0.15 * self.grid.cost
            feasible = margin >= 0.01
            confidence = (margin / 0.02).clamp(0, 1)
        else:
            risk = raw[..., :N_GRID].sigmoid()
            if self.method == "swing":
                risk = torch.maximum(risk, raw[..., N_GRID:].sigmoid())
            score = risk + 0.08 * self.grid.cost
            feasible = risk < 0.35
            confidence = ((0.35 - risk) / 0.25).clamp(0, 1)
        idx = score.masked_fill(~feasible, torch.inf).argmin(-1)
        gate = confidence.gather(-1, idx.unsqueeze(-1)).squeeze(-1) * feasible.any(-1)
        return self.grid.offsets[idx], gate, idx

    def forward(self, y, phase):
        raw = self.predict(y).unflatten(-1, (4, -1))
        offset, gate, _ = self.select(raw.detach())
        # Operate on a displacement from the nominal step, not on world XY.
        # Limit the correction independently of the main policy command.
        gain = 0.35 * self.inverse + 2.0 * self.adjust.tanh()
        delta = (gain * offset.unsqueeze(-2)).sum(-1)
        weight = gate * swing_gate(phase)
        action = 0.20 * torch.tanh(delta / 0.20) * weight.unsqueeze(-1)
        return raw, action.flatten(-2)

    def auxiliary_loss(self, raw, labels, *, mask=None):
        """Counterfactual geometric targets, never treated as contact telemetry."""
        ref, valid = self.grid.reference_index(labels)
        if self.method == "direct":
            pred = raw[..., :2].tanh()
            target = self.grid.offsets[ref] / SPAN
            err = F.smooth_l1_loss(pred, target, beta=0.25, reduction="none").mean(-1)
            valid_xy = valid if mask is None else valid & mask[..., None]
            xy = (err * valid_xy).sum() / valid_xy.sum().clamp_min(1)
            loss = xy + 0.25 * frame_mean(F.binary_cross_entropy_with_logits(raw[..., 2], valid.float(), reduction="none"), mask)
        elif self.method == "clearance":
            loss = frame_mean(F.smooth_l1_loss(raw.tanh(), labels[..., 1] / MAX_GAP, beta=0.125, reduction="none"), mask)
        else:
            target = labels[..., 0]
            if self.method == "swing":
                target = torch.cat((target, labels[..., 2]), -1)
            loss = frame_mean(F.binary_cross_entropy_with_logits(raw, target, reduction="none"), mask)
        with torch.no_grad():
            shift, confidence, idx = self.select(raw)
            accepted = confidence > 0
            both = accepted & valid
            distance = (shift - self.grid.offsets[ref]).norm(dim=-1)
            # Conditional rates are divided by their coverage after pooling PPO batches.
            metrics = {
                "placement_available": frame_mean(valid.float(), mask),
                "placement_accept": frame_mean(accepted.float(), mask),
                "placement_matched": frame_mean(both.float(), mask),
                "placement_choice_error_mm": 1000 * frame_mean((distance * both), mask),
            }
            if idx is not None:
                picked = labels[..., 0].gather(-1, idx.unsqueeze(-1)).squeeze(-1)
                metrics["placement_selected_risk"] = frame_mean((picked * accepted), mask)
            if self.method in ("probability", "swing"):
                pred = raw[..., :N_GRID].sigmoid()
                metrics["placement_endpoint_brier"] = frame_mean((pred - labels[..., 0]).square(), mask)
                metrics["placement_endpoint_mean"] = frame_mean(pred, mask)
                metrics["placement_endpoint_target"] = frame_mean(labels[..., 0], mask)
                dangerous = labels[..., 0] > 0.5
                metrics["placement_danger_fraction"] = frame_mean(dangerous.float(), mask)
                metrics["placement_false_safe"] = frame_mean((dangerous & (pred < 0.35)).float(), mask)
                if self.method == "swing":
                    path = raw[..., N_GRID:].sigmoid()
                    metrics["placement_swing_brier"] = frame_mean((path - labels[..., 2]).square(), mask)
            if self.method == "clearance":
                metrics["placement_gap_mae_mm"] = 1000 * frame_mean((MAX_GAP * raw.tanh() - labels[..., 1]).abs(), mask)
        return loss, metrics
