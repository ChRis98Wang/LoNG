"""T1 swing servo for an odometry-locked target. No contact or terrain inputs."""

import math

import torch

from .angles import safe_atan2
from .odometry import _constants


def inverse_centres(points):
    """Inverse of odometry.foot_centres on T1's downward, flexed-knee branch.

    Roll rotates the lateral offset and the sagittal chain together. Undo
    that rotation first. The forefoot's off-axis centre shifts the effective
    length and angle of the lower link. Limit unreachable requests away from
    full extension/folding. All denominators below stay positive on T1.
    """
    x, y, z = points.unbind(-1)
    upper, lower, x0, toe, y0, lateral = _constants(points.device, points.dtype)
    x, y = x - x0, y - y0
    down = (y.square() + z.square() - lateral.square()).clamp_min(0.08**2).sqrt()
    roll = torch.atan(y / (-z).clamp_min(0.08)) - torch.atan(lateral / down)
    length = (lower.square() + toe.square()).sqrt()
    cosine = (x.square() + down.square() - upper.square() - length.square()) / (
        2 * upper * length
    )
    cosine = cosine.clamp(-0.90, 0.995)
    bend = -cosine.acos()
    pitch = torch.atan(-x / down) - torch.atan(
        length * bend.sin() / (upper + length * cosine)
    )
    knee = bend + torch.atan(toe / lower)
    return torch.stack((roll, pitch, knee), -1).flatten(1)


def swing_envelope(phase):
    """Acquire before liftoff. Reach full tracking by phase .76, unload smoothly in stance."""
    sine, cosine = phase.reshape(-1, 4, 2).unbind(-1)
    p = (safe_atan2(sine, cosine) / math.tau).remainder(1.0)
    activity = (sine.square() + cosine.square()).sqrt().clamp_max(1.0)
    ramp = torch.where(p < 0.15, 1 - p / 0.15, (p - 0.56) / 0.20).clamp(0, 1)
    weight = activity * ramp.square() * (3 - 2 * ramp)
    u = ((p - 0.60) / 0.40).clamp(0, 1)
    return weight, (4 * u * (1 - u)).square()


def leg_correction(
    target,
    measured,
    nominal,
    body_to_level,
    phase,
    confidence,
    base,
    home,
    home_z,
    scale,
    adjust,
):
    """Return a residual for the actor mean and the diagnostic phase weight.

    Horizontal servo errors are in the current level yaw frame, in metres.
    The foot's vertical path stays with the locomotion policy, with at most
    18 mm extra requested lift for a low swing. The inverse uses body axes.
    """
    weight, arc = swing_envelope(phase)
    feedforward = target - nominal[..., :2]
    feedback = (target - measured[..., :2]).clamp(-0.08, 0.08)
    change = (0.88 * feedforward + 0.12 * feedback).clamp(-0.09, 0.09)
    lift = (home_z + 0.065 - nominal[..., 2]).clamp(0, 0.018) * arc
    desired = nominal + torch.cat((change, lift.unsqueeze(-1)), -1)
    q = inverse_centres(desired @ body_to_level.transpose(1, 2))
    trim = (2 * adjust.tanh() * change.unsqueeze(-2)).sum(-1).flatten(1)
    command = ((q - home) / scale + trim).clamp(-1, 1)

    # Bound the change relative to the command the actuator would actually
    # receive. Otherwise an already saturated mean can swallow inward motion.
    bounded = base.clamp(-1, 1)
    step = (command - bounded).clamp(-0.90, 0.90).reshape(-1, 4, 3)
    gain = (weight * confidence).clamp(0, 1).unsqueeze(-1)
    residual = (bounded - base).reshape(-1, 4, 3) + gain * step
    return torch.where(gain > 0, residual, 0.0).flatten(1), weight
