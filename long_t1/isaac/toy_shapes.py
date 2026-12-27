"""Seeded, two-part static toys. Physical shapes, depth and labels share these boxes."""

import numpy as np

from .toy_world import BOOTSTRAP_SCENES, MAX_TOY_BOXES, TOY_COUNTS, TOY_SCENES

MAX_TOY_PARTS = 2 * MAX_TOY_BOXES

# Integer faces give exactly matching float32 seams, even in metre coordinates.
# The 16 x 8 allocation spans x=[0.6035, 2.6661], |y|<=0.5079 m. This leaves
# room to translate a whole lane by +/-5 cm forward and +/-4 cm sideways.
_UNITS = 4096
_CELL = np.array([528, 520])
_ORIGIN = np.array([2472, -4 * _CELL[1]])
_PAD = 16


def _cells(rng, count):
    """Four distributed foot-path encounters, then uniformly fill unused cells."""
    # Start beyond the head blind zone. Put an obstacle near each nominal foot
    # track and two closer to the middle, in a different order for every layout.
    x = 2 + 3 * np.arange(4) + rng.integers(3, size=4)
    y = rng.permutation([2, 3, 4, 5])
    first = x * 8 + y
    free = np.delete(np.arange(16 * 8), first)
    ids = np.concatenate((first, rng.permutation(free)[: count - 4]))
    return np.column_stack(np.divmod(ids, 8))


def fixed_parts(scene: str, seed: int, variant: int) -> np.ndarray:
    """Return [192,5] lane-local [cx,cy,hx,hy,top] in metres, padded by zeros.

    Part index // 2 gives the zero-based logical toy ID. Each adjacent pair
    touches along one vertical face and has disjoint interiors. A layout is a
    pure function of scene, layout seed and nonnegative variant.
    """
    if not isinstance(variant, (int, np.integer)) or variant < 0:
        raise ValueError("Expected a nonnegative toy variant")
    result = np.zeros((MAX_TOY_PARTS, 5), dtype=np.float32)
    if scene in BOOTSTRAP_SCENES:
        return result
    if scene not in TOY_SCENES:
        raise ValueError(f"Expected a fixed T1 scene, got {scene!r}")

    level = TOY_SCENES.index(scene)
    count = TOY_COUNTS[level]
    rng = np.random.default_rng((int(seed) & 0xFFFFFFFF, level, int(variant)))
    cells = _cells(rng, count)
    # All envelopes fit in distinct cells, including the 96-toy scene.
    size = rng.integers(320, 481, size=(count, 2))
    offset = rng.integers(_PAD, _CELL - size - _PAD + 1)
    for row in (2, 5):
        i = np.flatnonzero(cells[:4, 1] == row)[0]
        gap = rng.integers(_PAD, 48)
        offset[i, 1] = gap if row == 5 else _CELL[1] - size[i, 1] - gap
    origin = _ORIGIN + cells * _CELL + offset

    # Split a local rectangle into a crossbar and a stem. Centre the stem
    # for a T, align it to one side for an L, or vary the height for a step.
    kind = rng.permutation(np.arange(count) % 3)
    step = kind == 2
    orientation = rng.integers(4, size=count)
    swap = orientation % 2 == 1
    length, width = np.where(swap[:, None], size[:, ::-1], size).T
    split = rng.integers(36, 61, size=count) * length // 100
    stem = np.where(step, width, rng.integers(40, 68, size=count) * width // 100)
    side = rng.integers(2, size=count)
    inset = np.where(kind == 0, (width - stem) // 2, side * (width - stem))
    lo = np.zeros((count, 2, 2), dtype=np.int64)
    hi = np.empty_like(lo)
    lo[:, 1] = np.column_stack((split, inset))
    hi[:, 0] = np.column_stack((split, width))
    hi[:, 1] = np.column_stack((length, inset + stem))
    reverse = orientation >= 2
    lo[reverse, :, 0], hi[reverse, :, 0] = (
        length[reverse, None] - hi[reverse, :, 0],
        length[reverse, None] - lo[reverse, :, 0],
    )
    lo[swap] = lo[swap, :, ::-1]
    hi[swap] = hi[swap, :, ::-1]
    parts = result[: 2 * count].reshape(count, 2, 5)
    parts[..., :2] = (2 * origin[:, None] + lo + hi) / (2 * _UNITS)
    parts[..., 2:4] = (hi - lo) / (2 * _UNITS)
    parts[..., 4] = rng.uniform(0.025, 0.066999, size=(count, 1))
    parts[step, 0, 4] = rng.uniform(0.025, 0.042, size=step.sum())
    parts[step, 1, 4] = rng.uniform(0.050, 0.066999, size=step.sum())
    return result
