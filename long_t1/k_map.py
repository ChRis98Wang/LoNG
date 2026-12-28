"""K-style map concatenation on the same sensor evidence used for foot selection.

Toy K (e4b1ac0, map_history.py) stores risk/coverage rasters, then warps and
fuses their history. LoNG already aligns ToF heights in SpatialMemory. Read its
current foot queries once, without a second FIFO, warp or visibility lifetime.
These scores are geometric cues. The event head learns collision probabilities.
"""

import torch
from torch import Tensor

MAP_DIM = 10


def _directions(grid: Tensor, reduce) -> Tensor:
    """Center candidate and four half-planes in the current heading.

    Lattice orders x first (row), then y (column). A diagonal hazard must
    register in both directions, so a front-left toy differs from front-right.
    Each support fraction is local to one half-plane, never summed over them.
    """
    axes = (-2, -1)
    return torch.stack((
        grid[..., 2, 2],
        reduce(grid[..., 3:, :], dim=axes),
        reduce(grid[..., :2, :], dim=axes),
        reduce(grid[..., :, 3:], dim=axes),
        reduce(grid[..., :, :2], dim=axes),
    ), dim=-1)


def map_context(foothold_map: Tensor) -> Tensor:
    """Convert [...,4,25,2] height/support into [...,4,10] actor features.

    Per FL/FR/RL/RR leg, return peak geometric risk and then mean support,
    each in center, forward, backward, left (+y), right (-y) order. The
    source support already fades with age. A single visible protrusion must
    retain its peak even if its neighbors have expired.
    """
    if not torch.jit.is_tracing() and foothold_map.shape[-3:] != (4, 25, 2):
        raise ValueError("Expected a [...,4,25,2] foothold map")
    height, support = foothold_map.unflatten(-2, (5, 5)).unbind(-1)
    valid = (support > 0) & torch.isfinite(support) & torch.isfinite(height)
    support = torch.where(valid, support.clamp_max(1.0), 0.0)
    # Soft edge at the task's 15 mm obstacle threshold. At 25 mm (smallest
    # configured toy) the cue saturates. Unknown has neutral score and zero
    # support, unlike an observed flat floor. Do not multiply peaks by age.
    obstacle = ((height - 0.005) * 50.0).clamp(0.0, 1.0)
    peak = _directions(torch.where(valid, obstacle, 0.0), torch.amax)
    coverage = _directions(support, torch.mean)
    score = torch.maximum(peak, 0.5 * (1.0 - coverage))
    return torch.cat((score, coverage), dim=-1)


def mirror_context(context: Tensor) -> Tensor:
    """Reflect [...,4,10] across y=0, swapping FL/FR, RL/RR and +y/-y."""
    if not torch.jit.is_tracing() and context.shape[-2:] != (4, MAP_DIM):
        raise ValueError("Expected a [...,4,10] map context")
    legs = context.unflatten(-2, (2, 2)).flip(-2).flatten(-3, -2)
    groups = legs.unflatten(-1, (2, 5))
    return torch.cat((groups[..., :3], groups[..., 3:].flip(-1)), dim=-1).flatten(-2)
