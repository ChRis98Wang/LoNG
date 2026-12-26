"""Offline geometry reference for the 250 candidate labels. No inference-time simulator inputs."""

import torch
from long_t1.isaac.placement_labels import (
    _HALF_WIDTH,
    _JITTER,
    _WHEEL_RADIUS,
    PlacementLabels,
)
from torch.nn import functional as F


class GeometryTargets:
    """Lane-aligned wheel footprint as in LoNG. Straight centre sweep.
    Uses true lane boxes ONLY for training. Do not pass these to the actor.
    """

    def __init__(self, boxes_cpu, device, samples=8):
        if samples < 1:
            raise ValueError("samples must be positive")
        self.base = PlacementLabels(boxes_cpu, device, "swing")
        self.boxes = boxes_cpu.float().to(device)
        u = ((torch.arange(samples, device=device) + 0.5) / samples * 2 - 1) * _JITTER
        self.jitter = torch.cartesian_prod(u, u)

    @torch.no_grad()
    def rear_sweep(self, boxes, centres, delta):
        """[B,J,5] lane boxes, [B,2,K,2] centres, [B,2,2] displacement in lane XY.
        Probability of overlap anywhere in the closed interval [landing, end of roll].
        Common XY perturbation over the full interval. Integrate the union, not the sum.
        """
        # Expand each box by the wheel's floor-contact chord and lateral half-width.
        height = boxes[..., 4]
        chord = (
            (_WHEEL_RADIUS**2 - (_WHEEL_RADIUS - height).clamp_min(0).square()).clamp_min(0).sqrt()
        )
        ext = boxes[..., 2:4] + torch.stack((chord, torch.full_like(chord, _HALF_WIDTH)), -1)
        lo = (boxes[..., :2] - ext)[:, None, None, :, :]
        hi = (boxes[..., :2] + ext)[:, None, None, :, :]
        vel = delta[:, :, None, None, :]
        still = vel.abs() < 1e-8
        inv = torch.where(still, torch.ones_like(vel), vel).reciprocal()
        total = centres.new_zeros(centres.shape[:-1])
        for shift in self.jitter:
            start = centres[:, :, :, None, :] + shift
            near = (lo - start) * inv
            far = (hi - start) * inv
            a = torch.where(still, torch.zeros_like(near), torch.minimum(near, far))
            b = torch.where(still, torch.ones_like(far), torch.maximum(near, far))
            inside = (~still | ((start >= lo) & (start <= hi))).all(-1)
            overlap = a.amax(-1).clamp_min(0) <= b.amin(-1).clamp_max(1)
            hits = inside & overlap & (height[:, None, None, :] > 0)
            total += hits.any(-1).float()
        return total / len(self.jitter)

    @torch.no_grad()
    def __call__(self, levels, pos, yaw, feet, candidates, roll_body):
        """candidates [B,4,25,2] from Lattice, roll_body [B,2,2] in metres.
        Use an onboard estimate for roll_body, e.g. heading-frame speed times support time.
        """
        if candidates.shape[1:] != (4, 25, 2) or roll_body.shape[1:] != (2, 2):
            raise ValueError("Expected 4 x 25 XY candidates and 2 rear XY displacements")
        labels = self.base(levels, pos, yaw, feet, candidates)
        c, s = yaw.cos(), yaw.sin()
        R = torch.stack([c, s, -s, c], -1).reshape(-1, 2, 2)
        xy = candidates[:, 2:].flatten(1, 2) @ R + pos[:, None, :2]
        roll = self.rear_sweep(self.boxes[levels.long()], xy.reshape(-1, 2, 25, 2), roll_body @ R)
        return torch.cat(
            [labels[..., 0].flatten(1), labels[..., 2].flatten(1), roll.flatten(1)], -1
        )


def field_loss(logits, target):
    """Equal task weights, not prior-calibrated. Report Brier per label separately."""
    if logits.shape != target.shape or logits.shape[-1] != 250:
        raise ValueError("Expected matching (...,250) tensors")
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return torch.stack([x.mean() for x in loss.split([100, 100, 50], -1)]).mean()


def test_reference():
    from long_t1.placement import Lattice

    boxes = torch.tensor(
        [[[0.12, 0.0, 0.01, 0.01, 0.07], [0.12, 0.0, 0.01, 0.01, 0.07], [0.0, 0.0, 1.0, 1.0, 0.0]]]
    )
    g = GeometryTargets(boxes, "cpu")
    centres = torch.zeros(1, 2, 25, 2)
    # Left rolling 40 mm just reaches the expanded boundary, right 80 mm crosses it.
    delta = torch.tensor([[[0.04, 0], [0.08, 0]]])
    p = g.rear_sweep(boxes, centres, delta)
    torch.testing.assert_close(p[0, :, 0], torch.tensor([0.5, 1.0]))
    assert (g.rear_sweep(boxes, centres, -delta) == 0).all()
    assert (g.rear_sweep(boxes, centres, delta * 0) == 0).all()
    assert (g.rear_sweep(boxes, centres, delta * 10) == 1).all()
    centres[:, :, :, 1] = 0.07
    assert (g.rear_sweep(boxes, centres, delta) == 0).all()
    centres[:, :, :, 0] = 0.12
    assert (g.rear_sweep(boxes, centres, torch.tensor([[[0.0, -0.1], [0.0, -0.1]]])) == 1).all()
    candidates = Lattice()(torch.zeros(2, 47), torch.zeros(2, 5))
    feet = torch.cat(
        (candidates[:, :, 12], torch.tensor([0.022, 0.022, 0.07, 0.07]).expand(2, 4).unsqueeze(-1)),
        -1,
    )
    target = g(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 3),
        torch.tensor([0.0, 0.3]),
        feet,
        candidates,
        delta.expand(2, 2, 2),
    )
    assert target.shape == (2, 250) and target.min() >= 0 and target.max() <= 1
    assert (target[:, 100:200] >= target[:, :100]).all()
    logits = torch.zeros_like(target, requires_grad=True)
    field_loss(logits, target).backward()
    assert all(t.abs().sum() > 0 for t in logits.grad.split([100, 100, 50], -1))
    print("Geometry, label order, bounds and BCE gradients OK")


if __name__ == "__main__":
    test_reference()
