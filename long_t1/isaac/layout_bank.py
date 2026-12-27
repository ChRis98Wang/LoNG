"""Static Newton geometry, with independent episode placement in each clone.

The robot and its task frame move together within a randomly chosen physical
lane. Precomputed supervision tables stay in the original (unshifted) lane.
"""

from __future__ import annotations

import numpy as np
import torch

from .toy_world import (
    ALL_TOY_SCENES,
    BOOTSTRAP_SCENES,
    TOY_SCENES,
    ToyFieldSpec,
    toy_courses,
)

# More layouts on sparse levels. Limit the number of static bodies and ray triangles.
VARIANTS = (8, 6, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2)


def scenes_for(key):
    if key == "staged_curriculum":
        return ALL_TOY_SCENES
    if key == "curriculum":
        return TOY_SCENES
    if key in ALL_TOY_SCENES:
        return (key,)
    raise ValueError(f"Unknown toy scene {key}")


def lanes_per_level(key, variant=-1):
    if variant < -1:
        raise ValueError("Invalid layout variant")
    return tuple(
        1 if variant >= 0 or s in BOOTSTRAP_SCENES else VARIANTS[TOY_SCENES.index(s)]
        for s in scenes_for(key)
    )


def physical_courses(key, seed, *, random_shapes=False, variant=-1):
    """Identical source for Newton colliders, ray mesh and simulation labels."""
    if not random_shapes:
        return toy_courses(key, seed)
    from .toy_shapes import fixed_parts

    lanes = []
    for scene, size in zip(scenes_for(key), lanes_per_level(key, variant), strict=True):
        for j in range(size):
            lanes.append(fixed_parts(scene, seed, j if variant < 0 else variant))
    size = len(lanes)
    offsets = (
        np.arange(size, dtype=np.float32) - (size - 1) * 0.5
    ) * ToyFieldSpec().lane_spacing
    return offsets, np.stack(lanes), size


class EpisodeLayouts:
    """Independent per-env selection. Only reset lanes are modified."""

    def __init__(self, n, device, key, variant=-1):
        self.counts = lanes_per_level(key, variant)
        self.starts = tuple(int(v) for v in np.cumsum((0, *self.counts[:-1])))
        self.scenes = scenes_for(key)
        self.pin = variant
        self.rows = torch.zeros(n, device=device, dtype=torch.long)
        # A reset may cover both empty lanes and toy lanes. Index these small
        # tables on device without grouping or reading environment IDs on CPU.
        self._first = self.rows.new_tensor(self.starts)
        self._count = self.rows.new_tensor(self.counts)
        self._empty = torch.tensor(
            [scene in BOOTSTRAP_SCENES for scene in self.scenes], device=device
        )
        self.variants = torch.full_like(self.rows, -1)
        self.shift = torch.zeros(n, 3, device=device)
        self.span = self.shift.new_tensor([0.05, 0.04, 0.0])

    def reset(self, ids, level, rng):
        if torch.is_tensor(level):
            first, count, empty = self._first[level], self._count[level], self._empty[level]
        else:
            first, count = self.starts[level], self.counts[level]
            empty = self.scenes[level] in BOOTSTRAP_SCENES
            if empty:
                self.rows[ids] = first
                self.variants[ids] = -1
                self.shift[ids] = 0
                return
        if self.pin >= 0:
            self.rows[ids] = first
            self.variants[ids] = torch.where(empty, -1, self.pin) if torch.is_tensor(level) else self.pin
            self.shift[ids] = 0
            return
        # Draw uniformly. If the previous layout belongs to this level, exclude it.
        u = torch.rand((ids.numel(), 4), device=self.rows.device, generator=rng)
        old = self.rows[ids] - first
        skip = (self.variants[ids] >= 0) & (old >= 0) & (old < count) & (count > 1)
        pick = (u[:, 0] * (count - skip.long())).long()
        pick += (skip & (pick >= old)).long()
        self.rows[ids] = pick + first
        shift = (2 * u[:, 1:] - 1) * self.span
        if torch.is_tensor(level):
            pick.masked_fill_(empty, -1)
            shift.masked_fill_(empty[:, None], 0.0)
        self.variants[ids] = pick
        self.shift[ids] = shift

    def place(self, ids, level, rng, origins, base, offsets, boxes, bank):
        self.reset(ids, level, rng)
        rows, delta = self.rows[ids], self.shift[ids]
        # Local toy coordinates gain delta if the start pose moves by -delta.
        origins[ids] = base[ids] + offsets[rows] - delta
        parts = bank[rows]
        parts[..., :2] += delta[:, None, :2] * (parts[..., 4:] > 0)
        boxes[ids] = parts

    def query_xy(self, xy):
        return xy - self.shift[:, None, :2]

    def label_inputs(self, pos, feet):
        return pos - self.shift, feet - self.shift[:, None]
