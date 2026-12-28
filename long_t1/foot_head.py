"""One policy input for deployment and PPO. No motor-space correction."""

import torch
from torch.nn import functional as F

from .angles import safe_atan2
from .isaac.precision_course import VARIANTS
from .k_map import MAP_DIM, map_context, mirror_context
from .lock import LOCK_WIDTH, _rotate
from .odometry import foot_centres, rotation

CONTROL = "foot-head-v1"
RISK = ("risk", "full")
MAP = ("map", "map-lead", "full")
LEAD = ("lead", "map-lead", "full")
CORE = 20  # 4 x XY, 4 enabled, 4 x sin/cos


def condition_width(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown actor variant {variant!r}")
    return (
        CORE
        + 8 * (variant in RISK)
        + 4 * MAP_DIM * (variant in MAP)
        + 4 * (variant in LEAD)
    )


def _swap(x, channels):
    return x.unflatten(-1, (2, 2, channels)).flip(-2).flatten(-3)


def mirror_condition(x, variant):
    """Mirror the historical observation, including any frozen risk input."""
    dx, dy = _swap(x[..., :8], 2).unflatten(-1, (4, 2)).unbind(-1)
    parts = [
        torch.stack((dx, -dy), -1).flatten(-2),
        _swap(x[..., 8:12], 1),
        _swap(x[..., 12:CORE], 2),
    ]
    i = CORE
    if variant in RISK:
        parts.append(_swap(x[..., i : i + 8], 2))
        i += 8
    if variant in MAP:
        m = x[..., i : i + 4 * MAP_DIM].unflatten(-1, (4, MAP_DIM))
        parts.append(mirror_context(m).flatten(-2))
    if variant in LEAD:
        parts.append(_swap(x[..., -4:], 1))
    return torch.cat(parts, -1)


def _swing_risk(head, raw, route, valid, state, done):
    """The grid moves under the lock. Read a cell only when acquiring a target."""
    index = route[..., 1:2].long()
    path = raw[..., 25:50].gather(-1, index).sigmoid()
    event = raw[..., 50:].gather(-1, index).sigmoid()
    support = (
        head.support.float().unsqueeze(0).expand_as(raw[..., :25]).gather(-1, index)
    )
    blended = path + (event - path) * (support / (support + 64.0))
    fresh = torch.cat((path, blended), -1).unflatten(0, done.shape)
    previous = state[-1, :, :LOCK_WIDTH].reshape(-1, 4, 5)[..., :1] > 0
    held = state[-1, :, LOCK_WIDTH : LOCK_WIDTH + 8].reshape(-1, 4, 2)
    enabled = valid.unflatten(0, done.shape)
    if torch.jit.is_tracing() or done.size(0) == 1:
        return torch.where(previous, held, fresh[0]) * enabled[0]
    history = []
    for t, ended in enumerate(done):
        held = torch.where(previous, held, fresh[t]) * enabled[t]
        history.append(held)
        previous = enabled[t] & ~ended[:, None, None]
    return torch.cat(history)


@torch.no_grad()
def condition(variant, head, obs, state, done, raw, route, lock, lead):
    """Sensor-only actor features. Post-step labels are never read here."""
    decision = None
    if "foot_condition" in obs:
        # PPO: a changed selector/lead head cannot modify the sampled command.
        x = obs["foot_condition"].detach()
    else:
        phase = obs["phase"]
        valid = (route[..., :1] > 0) & (route[..., 2:3] > 0)
        if head.precision_stage == "park":
            target = error = route[..., 3:] * 0
        else:
            pose, proprio = obs["odom_pose"], obs["proprio"]
            target = _rotate(route[..., 3:] - pose[:, None, :2], -pose[:, 2])
            up = -F.normalize(proprio[:, 6:9], dim=-1)
            tilt = torch.stack(
                (
                    safe_atan2(up[:, 1], up[:, 2]),
                    -up[:, 0].clamp(-1, 1).asin(),
                    torch.zeros_like(up[:, 0]),
                ),
                -1,
            )
            measured = foot_centres(head.home + proprio[:, 9:21]) @ rotation(
                tilt
            ).transpose(1, 2)
            error = ((target - measured[..., :2]) / 0.06).clamp(-3, 3) * valid
        decision = torch.cat((route[..., :3], valid.float(), target), -1)
        parts = [error.flatten(1), valid.squeeze(-1).float(), phase]
        if variant in RISK:
            risk = _swing_risk(head, raw.flatten(0, 1), route, valid, state, done)
            parts.append(risk.flatten(1))
        if variant in MAP:
            parts.append(map_context(obs["foothold_map"]).flatten(1))
        if variant in LEAD:
            parts.append(lead.flatten(0, 1).sigmoid())
        x = torch.cat(parts, -1)
    x = x.unflatten(0, done.shape)
    if variant in RISK:
        # Reuse unused lock-row padding. Clear both pose and risk at reset.
        risk = x[-1, :, CORE : CORE + 8].masked_fill(done[-1, :, None], 0)
        lock = torch.cat(
            (lock[..., :LOCK_WIDTH], risk[None], lock[..., LOCK_WIDTH + 8 :]), -1
        )
    return x, lock, decision
