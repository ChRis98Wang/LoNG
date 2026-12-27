"""50 Hz residual leg odometry and supervised relative-pose errors in SE(2).

Each increment is horizontal translation in the previous yaw frame and a yaw
change in radians. The GRU only sees deployment sensors and analytic estimates.
Simulator truth belongs exclusively to the training loss.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

HORIZONS = (1, 5, 25, 50, 100)


class ResidualOdomGRU(nn.Module):
    """Correct an analytic increment. The initial correction is identically zero."""

    input_dim = 44 + 4 + 3
    hidden_dim = 128

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 64), nn.LayerNorm(64), nn.ELU()
        )
        self.cell = nn.GRUCell(64, self.hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, 64), nn.ELU(), nn.Linear(64, 3)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # Per-tick correction limits in metres, metres and radians.
        self.register_buffer(
            "scale", torch.tensor((0.02, 0.02, 0.04)), persistent=False
        )

    def initial_state(self, batch_size: int) -> Tensor:
        return self.scale.new_zeros(1, batch_size, self.hidden_dim)

    def _encode(self, features: Tensor) -> Tensor:
        # Preserve the 44 pre-scaled sensor features and four stance weights.
        return self.encoder(
            torch.cat((features[..., :-3], features[..., -3:] / self.scale), -1)
        )

    def _residual(self, hidden: Tensor) -> Tensor:
        return self.head(hidden).tanh() * self.scale

    def step(self, features: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """One observation [B,51] and already-masked hidden [1,B,128] → correction and next state."""
        hidden = self.cell(self._encode(features), h[0])
        return self._residual(hidden), hidden.unsqueeze(0)

    def forward(
        self, features: Tensor, h: Tensor, reset: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Replay [T,B,51]. Clear only the marked lanes before consuming each observation."""
        if (
            features.ndim != 3
            or features.size(-1) != self.input_dim
            or not features.size(0)
        ):
            raise ValueError("expected nonempty [T,B,51] odometry observations")
        if reset.shape != features.shape[:2] or reset.dtype != torch.bool:
            raise ValueError("expected a boolean [T,B] reset mask")
        if h.shape != (1, features.size(1), self.hidden_dim):
            raise ValueError("expected [1,B,128] initial hidden state")
        # Encode and decode the complete batch. Only the masked recurrence is sequential.
        hidden = h[0]
        sequence = []
        for sample, start in zip(
            self._encode(features).unbind(), reset.unbind(), strict=True
        ):
            hidden = self.cell(sample, hidden.masked_fill(start[:, None], 0.0))
            sequence.append(hidden)
        return self._residual(torch.stack(sequence)), hidden.unsqueeze(0)


def _prefix(values: Tensor) -> Tensor:
    return torch.cat((torch.zeros_like(values[:1]), values.cumsum(0)), dim=0)


def _poses(increments: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compose each path with its own heading. Prefix poses include an identity at t=0."""
    dx, dy, da = increments.unbind(-1)
    yaw = _prefix(da)
    c, s = yaw.cos(), yaw.sin()
    xy = torch.stack((c[:-1] * dx - s[:-1] * dy, s[:-1] * dx + c[:-1] * dy), -1)
    return _prefix(xy), yaw, c, s


def _relative(
    poses: tuple[Tensor, Tensor, Tensor, Tensor], k: int
) -> tuple[Tensor, Tensor]:
    """All overlapping k-step windows, each anchored at its own starting pose."""
    xy, yaw, c, s = poses
    dx, dy = (xy[k:] - xy[:-k]).unbind(-1)
    c, s = c[:-k], s[:-k]
    return torch.stack((c * dx + s * dy, c * dy - s * dx), -1), yaw[k:] - yaw[:-k]


def odom_loss(
    pred: Tensor, target: Tensor, reset: Tensor, valid: Tensor | None = None
) -> tuple[Tensor, dict[str, Tensor]]:
    """Supervise full predicted increments [T,B,3], after adding the analytic component.

    A true reset[t,b] starts a new independent segment before increment t. Mark
    valid[t,b] false to omit an absent label, including any reset with no motion
    sample. Metrics are detached device scalars. A zero count means no estimate.
    No integration window crosses a reset, missing label or the batch boundary.
    """
    if (
        pred.ndim != 3
        or pred.size(-1) != 3
        or pred.shape != target.shape
        or not pred.size(0)
    ):
        raise ValueError("expected matching nonempty [T,B,3] increments")
    if reset.shape != pred.shape[:2] or reset.dtype != torch.bool:
        raise ValueError("expected a boolean [T,B] reset mask")
    if valid is None:
        valid = torch.ones_like(reset)
    if valid.shape != reset.shape or valid.dtype != torch.bool:
        raise ValueError("expected a boolean [T,B] validity mask")

    # At 50 Hz the displacement may be millimetres. Keep the integration in
    # at least float32 even under mixed precision and mask absent labels first.
    dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    missing = ~valid
    estimate = _poses(pred.to(dtype).masked_fill(missing[..., None], 0.0))
    truth = _poses(target.detach().to(dtype).masked_fill(missing[..., None], 0.0))
    episode = reset.int().cumsum(0)
    gaps = _prefix(missing.int())

    metrics = {}
    losses, present = [], []
    for k in HORIZONS:
        if pred.size(0) < k:
            break
        # For [i,i+k), a reset at i is legal, any later one invalidates the span.
        windows = pred.size(0) - k + 1
        mask = (episode[k - 1 :] == episode[:windows]) & (gaps[k:] == gaps[:-k])
        count = mask.sum()
        denom = count.clamp_min(1)
        xy, yaw = _relative(estimate, k)
        ref_xy, ref_yaw = _relative(truth, k)
        error = xy - ref_xy
        angle = yaw - ref_yaw
        angle = torch.atan2(angle.sin(), angle.cos())
        # Scale the robust error by sqrt(time) so persistent velocity bias is
        # penalized more strongly than zero-mean sensor jitter.
        normalized = torch.cat(
            (error / 0.002, angle[..., None] / 0.005), -1
        ) / math.sqrt(k)
        costs = F.smooth_l1_loss(
            normalized, torch.zeros_like(normalized), reduction="none"
        ).mean(-1)
        losses.append((costs * mask).sum() / denom)
        present.append(count > 0)
        metrics[f"n_{k}"] = count
        metrics[f"xy_{k}_m"] = (error.detach().norm(dim=-1) * mask).sum() / denom
        metrics[f"yaw_{k}_rad"] = (angle.detach().abs() * mask).sum() / denom
    return torch.stack(losses).sum() / torch.stack(present).sum().clamp_min(1), metrics
