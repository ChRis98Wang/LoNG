"""V19: locked footholds with separate geometric and observed-event supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from .geometry_mask import frame_mean
from .lock import LockedPlacementHead
from .placement import MAX_GAP, N_GRID


def _geometric_score(grid, gap, path):
    safe = (gap >= 0.010) & (path < 0.35)
    score = ((0.025 - gap) / 0.025).clamp_min(0) + 0.15 * grid.cost + path
    return safe, score


def geometric_reference(grid, labels):
    """Training-only proxy. Apply the same endpoint and path gates as the actor."""
    safe, score = _geometric_score(grid, labels[..., 1], labels[..., 2])
    return score.masked_fill(~safe, torch.inf).argmin(-1), safe.any(-1)


class LegPlacementHead(LockedPlacementHead):
    """Score local offsets for each leg. No simulator inputs in the deployed path."""

    def __init__(self, hidden, scale, *, empirical):
        super().__init__(hidden, "clearance", scale, spatial=True, whole_leg=True)
        self.path = nn.Linear(hidden, 4 * N_GRID)
        nn.init.normal_(self.path.weight, std=0.002)
        nn.init.zeros_(self.path.bias)
        self.event = None
        if empirical:
            # Query at the actual acquisition time, before any event is observed.
            # Each leg and offset gets a separate state-conditioned logit.
            self.event = nn.Linear(hidden, 4 * N_GRID)
            self.context = nn.Linear(4, 1)
            nn.init.normal_(self.event.weight, std=0.002)
            nn.init.zeros_(self.event.bias)
            nn.init.zeros_(self.context.weight)
            nn.init.zeros_(self.context.bias)
            self.register_buffer("support", torch.zeros(4, N_GRID, dtype=torch.long))
        self.event_ranking = True
        self.field_gain = 1.0
        self.collection_logits = None

    def supervision_groups(self):
        """Disjoint predictors for Precision warm-up and online supervision."""
        modules = {"geometry": (self.predict, self.path, self.local)}
        if self.event is not None:
            modules["event"] = (self.event, self.context)
        if getattr(self, "lead", None) is not None:
            modules["lead"] = (self.lead,)
        return {
            kind: [p for module in group for p in module.parameters()]
            for kind, group in modules.items()
        }

    def scores(self, y, obs):
        gap = super().scores(y, obs)
        path = self.path(y).reshape(-1, 4, N_GRID)
        if self.event is None:
            return torch.cat((gap, path), -1)
        # A selected-only outcome must not change the dense geometric targets.
        height, confidence = obs["foothold_map"].unbind(-1)
        point = torch.stack(
            (
                gap.detach().tanh(),
                path.detach().sigmoid(),
                (height * 10).clamp(-2, 2) * confidence,
                confidence,
            ),
            -1,
        )
        event = self.event(y).reshape_as(gap) + self.context(point).squeeze(-1)
        return torch.cat((gap, path, event), -1)

    def select(self, raw):
        gap = MAX_GAP * raw[..., :N_GRID].tanh()
        path = raw[..., N_GRID : 2 * N_GRID].sigmoid()
        safe, score = _geometric_score(self.grid, gap, path)
        if self.event is not None and self.event_ranking:
            # Shrink sparse event estimates toward the geometric prior. A never
            # executed offset cannot become safe by extrapolating the event head.
            risk = raw[..., 2 * N_GRID :].sigmoid()
            weight = self.support.float() / (self.support.float() + 64.0)
            score = score + self.field_gain * weight * (risk - path).clamp_min(0.0)
        idx = score.masked_fill(~safe, torch.inf).argmin(-1)
        conf = (gap / 0.02).clamp(0, 1)
        gate = conf.gather(-1, idx.unsqueeze(-1)).squeeze(-1) * safe.any(-1)
        return self.grid.offsets[idx], gate, idx

    def auxiliary_loss(self, raw, labels, *, mask=None):
        if labels.shape[-1] != 3:
            raise ValueError("Whole-leg targets need endpoint risk, gap and swept risk")
        gap = raw[..., :N_GRID]
        path = raw[..., N_GRID : 2 * N_GRID]
        gap_loss = frame_mean(
            F.smooth_l1_loss(
                gap.tanh(), labels[..., 1] / MAX_GAP, beta=0.125, reduction="none"
            ),
            mask,
        )
        target = labels[..., 2]
        path_loss = frame_mean(
            F.binary_cross_entropy_with_logits(path, target, reduction="none"), mask
        )
        with torch.no_grad():
            metrics = {
                "placement_swing_brier": frame_mean(
                    (path.sigmoid() - target).square(), mask
                ),
                "placement_gap_mae_mm": 1000
                * frame_mean((MAX_GAP * gap.tanh() - labels[..., 1]).abs(), mask),
                "placement_path_loss": path_loss.detach(),
            }
        return gap_loss + 0.5 * path_loss, metrics

    def event_loss(self, raw, routes, targets):
        """Masked Bernoulli likelihood of the executed offset only."""
        logits = raw[..., 2 * N_GRID :].gather(-1, routes[..., 1:2].long()).squeeze(-1)
        valid = targets >= 0
        loss = F.binary_cross_entropy_with_logits(
            logits, targets.clamp_min(0), reduction="none"
        )
        return loss.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)

    @torch.no_grad()
    def count_executions(self, routes, targets):
        # Count each physical outcome once, regardless of PPO epochs or KL stops.
        index = routes[..., 1].long().reshape(-1, 4).T
        self.support.scatter_add_(1, index, (targets >= 0).long().reshape(-1, 4).T)
