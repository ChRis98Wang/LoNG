"""Static geometry supervision for the PFF-Lite swing and rolling fields."""

import torch
from torch import Tensor
from torch.nn import functional as F

from ..phase import PhaseConfig
from .placement_labels import _STEP, PlacementLabels

FIELD_WIDTHS = (4 * 25, 2 * 25)
FIELD_DIM = sum(FIELD_WIDTHS)
_GROUPS = ("swing", "roll")


class PFFLabels(PlacementLabels):
    """Swing for all feet and rolling for the rear wheels, both including landing.

    Landing and clearance stay in the diagnostic reference returned by both().
    Swing already includes the endpoint and rolling starts at that same point.
    Neither field needs a separate landing output. For each rear wheel, take the
    maximum footprint probability along a straight support segment, including
    both endpoints. This is a sampled lower bound on the swept union under a
    common position error (up to raster error). It can miss grazing contacts,
    simultaneous partial overlaps and turns. The offline 8x8 swept-intersection
    reference is more expensive and measures a different quantity.
    """

    output_dim = FIELD_DIM

    def __init__(self, boxes_cpu: Tensor, device, phase_cfg: PhaseConfig, *, intervals: int = 12):
        if intervals < 1:
            raise ValueError("roll intervals must be positive")
        super().__init__(boxes_cpu, device, "swing")
        # Use the actual rear duty factors. A nominal 0.2 m/s straight walk at
        # 1.65 Hz and duty 0.60 gives about 6 mm between the 12 samples.
        duration = torch.tensor(phase_cfg.duties[2:], device=device) / phase_cfg.frequency_hz
        fractions = torch.arange(1, intervals + 1, device=device, dtype=torch.float32) / intervals
        self.support_s = duration[None, :, None, None] * fractions

    @torch.no_grad()
    def __call__(
        self,
        levels: Tensor,
        pos: Tensor,
        yaw: Tensor,
        feet: Tensor,
        candidates: Tensor,
        speed_xy: Tensor,
    ) -> Tensor:
        """Return [N,150] with swing in FL, FR, RL, RR order, then roll in RL, RR order.

        Candidates and the estimated velocity are in the current yaw frame.
        Feet, pos, yaw and levels are training-only simulator measurements.
        """
        return self.both(levels, pos, yaw, feet, candidates, speed_xy)[1]

    @torch.no_grad()
    def both(
        self,
        levels: Tensor,
        pos: Tensor,
        yaw: Tensor,
        feet: Tensor,
        candidates: Tensor,
        speed_xy: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return reference labels [N,4,25,3] and packed risk targets [N,150] together."""
        n = levels.shape[0]
        if candidates.shape != (n, 4, 25, 2) or speed_xy.shape != (n, 2):
            raise ValueError("expected [N,4,25,2] candidates and [N,2] estimated velocity")
        labels = super().__call__(levels, pos, yaw, feet, candidates)
        land, swing = labels[..., 0], labels[..., 2]

        # All environments, both rear feet, all candidates and all support
        # samples use one bilinear lookup. Reuse the landing sample at t=0.
        px, py = (pos[:, :2].float() - self.origins[levels]).unbind(-1)
        u, v = candidates[:, 2:].float().unbind(-1)
        c, s = yaw.float().cos(), yaw.float().sin()
        dx, dy = speed_xy.float().unbind(-1)
        vx = (c * dx - s * dy) / _STEP
        vy = (s * dx + c * dy) / _STEP
        c, s = c[:, None, None], s[:, None, None]
        x0 = (px[:, None, None] + c * u - s * v) / _STEP
        y0 = (py[:, None, None] + s * u + c * v) / _STEP
        x = x0[..., None] + vx[:, None, None, None] * self.support_s
        y = y0[..., None] + vy[:, None, None, None] * self.support_s
        wheel = (2 * levels.int() + 1)[:, None, None, None] * (self.nx * self.ny)
        sampled = self._landing(wheel, x, y)[..., 0].amax(-1)
        roll = torch.maximum(land[:, 2:], sampled)
        return labels, torch.cat((swing.flatten(1), roll.flatten(1)), dim=-1)


def field_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Equal weight per head, irrespective of candidate count.

    Mask out empty-lane warmup rows. Divide the loss by the full minibatch
    size so a single toy episode cannot dominate an otherwise flat batch.
    Telemetry is conditional on valid rows. A zero valid fraction means
    the risk statistics are placeholders.
    """
    if logits.ndim == 0 or logits.shape != target.shape or logits.shape[-1] != FIELD_DIM:
        raise ValueError(f"expected matching (...,{FIELD_DIM}) PFF-Lite logits and targets")
    if valid is not None and valid.shape != logits.shape[:-1]:
        raise ValueError("expected one valid flag per PFF sample")
    weight = torch.ones_like(logits[..., 0], dtype=torch.float32) if valid is None else valid.float()
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    groups = loss.split(FIELD_WIDTHS, -1)
    total = torch.stack([(value.mean(-1) * weight).mean() for value in groups]).mean()
    with torch.no_grad():
        telemetry = {"pff_valid_fraction": weight.mean()}
        norm = weight / weight.sum().clamp_min(1)
        predictions = logits.sigmoid().split(FIELD_WIDTHS, -1)
        for key, pred, label in zip(_GROUPS, predictions, target.split(FIELD_WIDTHS, -1), strict=True):
            telemetry[f"pff_{key}_brier"] = ((pred - label).square().mean(-1) * norm).sum()
            telemetry[f"pff_{key}_target_mean"] = (label.mean(-1) * norm).sum()
            telemetry[f"pff_{key}_pred_mean"] = (pred.mean(-1) * norm).sum()
    return total, telemetry
