"""Training-only inverse kinematics labels for the T1 gait clock."""

from functools import lru_cache

import torch

from .isaac.world import specification
from .odometry import _constants, foot_centres


@lru_cache(maxsize=8)
def _limits(device, dtype):
    return (
        torch.tensor(specification()[2], device=device, dtype=dtype)
        .reshape(4, 3, 2)
        .unbind(-1)
    )


@torch.no_grad()
def ik_targets(stroke_xyz, home, action_scale):
    """Invert body-frame displacements in metres from the four home centres.

    Return normalized actions [..., 12] and validity [..., 4] in FL/FR/RL/RR
    order. Reject the entire leg if any joint cannot reproduce the request.
    """
    if (
        stroke_xyz.shape[-2:] != (4, 3)
        or home.shape != (12,)
        or action_scale.shape != (12,)
    ):
        raise ValueError(
            "expected strokes [..., 4, 3], home [12] and action_scale [12]"
        )
    points = foot_centres(home)[0] + stroke_xyz
    upper, lower, x0, toe, y0, lateral = _constants(points.device, points.dtype)
    x, y, z = points.unbind(-1)
    x, y = x - x0, y - y0

    # Undo hip roll before solving the downward, bent-knee branch. The
    # front sphere offset changes both the length and angle of its link.
    down2 = y.square() + z.square() - lateral.square()
    down = down2.clamp_min(0).sqrt()
    roll = torch.atan2(y, -z) - torch.atan2(lateral, down)
    length = (lower.square() + toe.square()).sqrt()
    cosine = (x.square() + down2 - upper.square() - length.square()) / (
        2 * upper * length
    )
    valid = (down2 > 0) & (cosine.abs() <= 1)
    bend = -cosine.clamp(-1, 1).acos()
    pitch = torch.atan2(-x, down) - torch.atan2(
        length * bend.sin(), upper + length * cosine
    )
    knee = bend + torch.atan2(toe, lower)
    q = torch.stack((roll, pitch, knee), -1)

    lo, hi = _limits(q.device, q.dtype)
    scale = action_scale.reshape(4, 3)
    action = (q - home.reshape(4, 3)) / scale
    # Allow floating-point FK/IK roundoff right at the normalized limit.
    tolerance = min(1e-5, 64 * torch.finfo(action.dtype).eps)
    valid &= (
        (q >= lo)
        & (q <= hi)
        & torch.isfinite(scale)
        & (scale > 0)
        & (action.abs() <= 1 + tolerance)
    ).all(-1)
    active = valid & (stroke_xyz != 0).any(-1)
    target = torch.where(active.unsqueeze(-1), action.clamp(-1, 1), 0.0)
    return target.flatten(-2), valid
