"""Pure LoNG 7-terrain suite: 6 original LoNG scenes + 'toy' precision-foothold scene."""

from __future__ import annotations

import numpy as np

from .isaac.toy_world import MAX_TOY_BOXES, ToyFieldSpec, sample_fan_goal_np, toy_layout

PURE_SCENES = ("flat", "post", "l_wall", "u_wall", "stairs", "mixed", "toy")
PURE_BUDGET_S = dict(flat=8, post=14, l_wall=20, u_wall=30, stairs=20, mixed=28, toy=18)


def pure_layout(name: str, seed: int, toy_count: int = 32) -> np.ndarray:
    """Return boxes [x, y, half_x, half_y, top_z] on z=0 plane. Start at (0, 0)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    if name == "flat":
        return np.empty((0, 5), dtype=np.float32)
    if name == "post":
        return np.array([[u(1.0, 1.4), u(-0.06, 0.06), 0.17, 0.17, 0.9]], dtype=np.float32)
    if name in ("l_wall", "u_wall"):
        x, y = u(0.85, 1.15), u(-0.06, 0.06)
        span, rear, half = u(0.67, 0.86), u(0.65, 0.85), 0.055
        arms = (-1, 1) if name == "u_wall" else (int(rng.choice([-1, 1])),)
        boxes = [(x, y, half, span + half, 0.95)]
        for side in arms:
            boxes.append(((x - half - rear) / 2, y + side * span, (x - half + rear) / 2, half, 0.95))
        return np.array(boxes, dtype=np.float32)
    if name == "stairs":
        x, run, rise = u(0.75, 0.85), u(0.28, 0.34), u(0.03, 0.07)
        return np.array(
            [(x + (i + 0.5) * run, 0.0, run / 2, 0.9, h * rise) for i, h in enumerate((1, 2, 3, 2, 1))],
            dtype=np.float32,
        )
    if name == "mixed":
        side = int(rng.choice([-1, 1]))
        return np.array(
            [
                (u(1.0, 1.2), 0.45 * side, 0.09, 0.58, 0.8),
                (2.0, 0.0, 0.25, 0.75, u(0.04, 0.09)),
                (u(2.8, 3.0), -0.45 * side, 0.09, 0.58, 0.8),
            ],
            dtype=np.float32,
        )
    if name == "toy":
        spec = ToyFieldSpec()
        boxes = toy_layout(int(toy_count), seed=seed, spec=spec, max_boxes=MAX_TOY_BOXES)
        return boxes[boxes[:, 4] > 0.0].astype(np.float32)
    raise ValueError(f"Unknown scene {name!r}, expected one of {PURE_SCENES}")


def pure_sample_goal(name: str, rng: np.random.Generator) -> np.ndarray:
    """Sample collision-free [x, y, yaw] for all 7 scenes."""
    u = rng.uniform
    if name == "flat":
        if rng.random() < 0.8:
            return np.array([u(0.8, 1.9), u(-0.25, 0.25), u(-0.22, 0.22)], dtype=np.float32)
        heading = int(rng.choice([-1, 1])) * u(0.55, 1.35)
        distance = u(0.9, 1.7)
        return np.array([distance * np.cos(heading), distance * np.sin(heading), heading], dtype=np.float32)
    if name in ("post", "l_wall", "u_wall"):
        return np.array([u(2.35, 3.2), u(-0.18, 0.18), u(-0.6, 0.6)], dtype=np.float32)
    if name in ("stairs", "mixed"):
        return np.array([u(3.3 if name == "stairs" else 3.95, 4.8), u(-0.35, 0.35), u(-0.6, 0.6)], dtype=np.float32)
    if name == "toy":
        return sample_fan_goal_np(1, rng)[0].astype(np.float32)
    raise ValueError(f"Unknown scene {name!r}, expected one of {PURE_SCENES}")
