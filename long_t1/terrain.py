"""Seeded T1 courses (6 original LoNG terrains + 7th precision-foothold 'toy' terrain up to 96 toys)."""

from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

SCENES = ("flat", "post", "l_wall", "u_wall", "stairs", "mixed", "toy")
MAX_TOY_BOXES = 96
_MJCF = Path(__file__).with_name("assets") / "t1.xml"


def _toy_layout(seed: int, max_boxes: int = MAX_TOY_BOXES) -> np.ndarray:
    """Jittered grid placement of up to 96 non-overlapping low-profile toys (2.5-6.7 cm)
    with guaranteed 0.55 m start/goal clearance and a passable foothold corridor."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    # Target density between 24 and max_boxes (up to 96)
    target = int(rng.integers(min(24, max_boxes), max_boxes + 1))
    # 16 x 8 cell grid covering x in [0.45, 3.05], y in [-0.55, 0.55] -> 128 cells >= 96
    xs = np.linspace(0.53, 2.97, 16)
    ys = np.linspace(-0.48, 0.48, 8)
    cells = [(float(cx), float(cy)) for cx in xs for cy in ys]
    rng.shuffle(cells)

    # Reserve a gentle sinusoidal foothold corridor (half-width 0.12 m) so path is always solvable
    phase = float(u(0.0, 2.0 * np.pi))
    amp = float(u(0.08, 0.24))

    boxes: list[tuple[float, float, float, float, float]] = []
    for cx, cy in cells:
        if len(boxes) >= target:
            break
        x = cx + float(u(-0.045, 0.045))
        y = cy + float(u(-0.035, 0.035))
        hx = float(u(0.035, 0.075))
        hy = float(u(0.035, 0.070))
        top = float(u(0.025, 0.067))
        if (x * x + y * y) ** 0.5 < 0.55:
            continue
        if ((x - 3.27) ** 2 + y * y) ** 0.5 < 0.55:
            continue
        corridor_y = amp * np.sin(2.0 * np.pi * (x - 0.45) / 2.60 + phase)
        if abs(y - corridor_y) < 0.12 + hy:
            continue
        boxes.append((x, y, hx, hy, top))
    return np.array(boxes[:max_boxes], dtype=np.float64) if boxes else np.empty((0, 5))


def layout(name: str, seed: int) -> np.ndarray:
    """Boxes [x, y, half_x, half_y, top_z] on the z=0 plane. Start at (0, 0)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    if name == "flat":
        return np.empty((0, 5))
    if name == "post":
        return np.array([[u(1.0, 1.4), u(-0.06, 0.06), 0.17, 0.17, 0.9]])
    if name in ("l_wall", "u_wall"):
        x, y = u(0.85, 1.15), u(-0.06, 0.06)
        span, rear, half = u(0.67, 0.86), u(0.65, 0.85), 0.055
        arms = (-1, 1) if name == "u_wall" else (rng.choice([-1, 1]),)
        boxes = [(x, y, half, span + half, 0.95)]
        for side in arms:
            boxes.append(((x - half - rear) / 2, y + side * span,
                          (x - half + rear) / 2, half, 0.95))
        return np.array(boxes)
    if name == "stairs":
        x, run, rise = u(0.75, 0.85), u(0.28, 0.34), u(0.03, 0.07)
        return np.array([(x + (i + 0.5) * run, 0, run / 2, 0.9, h * rise)
                         for i, h in enumerate((1, 2, 3, 2, 1))])
    if name == "mixed":
        side = rng.choice([-1, 1])
        return np.array([(u(1.0, 1.2), 0.45 * side, 0.09, 0.58, 0.8),
                         (2.0, 0, 0.25, 0.75, u(0.04, 0.09)),
                         (u(2.8, 3.0), -0.45 * side, 0.09, 0.58, 0.8)])
    if name == "toy":
        return _toy_layout(seed, max_boxes=MAX_TOY_BOXES)
    raise ValueError(f"Unknown scene {name!r}, expected one of {SCENES}")


def sample_goal(name: str, rng: np.random.Generator) -> np.ndarray:
    """Sample a collision-free [x, y, yaw] independently of the layout seed."""
    u = rng.uniform
    if name == "flat":
        if rng.random() < 0.8:
            return np.array([u(0.8, 1.9), u(-0.25, 0.25), u(-0.22, 0.22)])
        heading = rng.choice([-1, 1]) * u(0.55, 1.35)
        distance = u(0.9, 1.7)
        return np.array([distance * np.cos(heading), distance * np.sin(heading), heading])
    if name in ("post", "l_wall", "u_wall"):
        return np.array([u(2.35, 3.2), u(-0.18, 0.18), u(-0.6, 0.6)])
    if name in ("stairs", "mixed"):
        return np.array([u(3.3 if name == "stairs" else 3.95, 4.8),
                         u(-0.35, 0.35), u(-0.6, 0.6)])
    if name == "toy":
        return np.array([u(3.15, 3.45), u(-0.22, 0.22), u(-0.35, 0.35)])
    raise ValueError(f"Unknown scene {name!r}, expected one of {SCENES}")


def elevation(boxes: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Sample the highest surface at world points [..., 2]."""
    xy = np.asarray(xy)
    if xy.shape[-1:] != (2,):
        raise ValueError("Expected xy with last dimension 2")
    z = np.zeros(xy.shape[:-1], dtype=np.result_type(xy.dtype, np.float32))
    for x, y, hx, hy, top in boxes:
        inside = (np.abs(xy[..., 0] - x) <= hx) & (np.abs(xy[..., 1] - y) <= hy)
        np.maximum(z, top, where=inside, out=z)
    return z


def model_for(name: str, seed: int, kp: float, kd: float) -> mujoco.MjModel:
    """Cached model, shared read-only. Create independent MjData per environment."""
    return _compile(name, 0 if name == "flat" else seed, kp, kd)


@lru_cache(maxsize=64)
def _compile(name: str, seed: int, kp: float, kd: float) -> mujoco.MjModel:
    if not np.isfinite([kp, kd]).all() or kp <= 0 or kd < 0:
        raise ValueError("Expected finite kp > 0 and kd >= 0")
    boxes = layout(name, seed)
    root = ET.parse(_MJCF).getroot()
    root.find("option").set("timestep", "0.001")
    for servo in root.findall("actuator/position"):
        servo.set("kp", str(kp))
        servo.set("kv", str(kd))
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        geom.set("group", "1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="8 8 0.1",
                  group="0", rgba="0.68 0.72 0.76 1")
    for i, (x, y, hx, hy, top) in enumerate(boxes):
        ET.SubElement(world, "geom", name=f"box_{i}", type="box", group="0",
                      pos=f"{x} {y} {top / 2}", size=f"{hx} {hy} {top / 2}",
                      rgba="0.22 0.44 0.52 1" if top > 0.4 else "0.72 0.49 0.26 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
