"""Offline visibility check for Spatial. No trained policy or contact dynamics.

Translate a level T1 head above the centreline. Query each toy centre when
the rear axle reaches that x. These are diagnostic queries, never actor inputs.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from long_t1.isaac import toy_train
from long_t1.isaac.frames import HeadToF
from long_t1.isaac.toy_world import TOY_SCENES, toy_courses
from long_t1.placement import Lattice


@torch.no_grad()
def probe(scene, seed, speed, scales, ttl_s=6.0):
    if not scales or not all(math.isfinite(s) and s > 0 for s in scales):
        raise ValueError("Expected finite positive odometry scales")
    if not 0.05 <= speed <= 1.0:
        raise ValueError("Choose a speed in [0.05, 1] m/s")
    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(ROOT / "configs/toy_isaac.yaml")
    )
    toy_train.configure_placement(cfg, "clearance")
    toy_train.configure_control(cfg, "spatial")
    cfg["spatial_ttl_s"] = ttl_s
    n = len(scales)
    camera = HeadToF(cfg, n, "cpu", corrupt=False)
    camera.reset(torch.arange(n))
    boxes = torch.tensor(toy_courses(scene, seed)[1][0])
    boxes = boxes[boxes[:, 4] > 0]
    axle = float(Lattice().neutral[2:, 0].mean())
    crossings = ((boxes[:, 0] - axle) / (0.02 * speed)).round().long()
    rays = boxes.repeat(n, 1, 1)
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, -1)
    results = []
    for tick in range(int(crossings.max()) + 1):
        x = tick * 0.02 * speed
        truth = torch.eye(4).repeat(n, 1, 1)
        truth[:, 0, 3] = x
        truth[:, 2, 3] = 0.40
        body = truth.clone()
        body[:, 0, 3] *= torch.tensor(scales)
        if tick % 5 == 0:
            depth, cam = camera._analytic_depth(truth[:, :3, 3], identity, rays)
        camera.sample(lambda d=depth, c=cam: (d, c), body, cam, truth)
        for j in (crossings == tick).nonzero().flatten().tolist():
            local = boxes[j, :2] - torch.tensor([x, 0.0])
            height, support = camera.memory.query(body, camera._now, local.expand(n, 2))
            for k, scale in enumerate(scales):
                results.append(
                    {
                        "toy": j + 1,
                        "speed": speed,
                        "scale": scale,
                        "x": float(boxes[j, 0]),
                        "y": float(boxes[j, 1]),
                        "height": float(boxes[j, 4]),
                        "memory_height": float(height[k]) if support[k] > 0 else None,
                        "support": float(support[k]),
                    }
                )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout-seed", type=int, default=2026)
    p.add_argument("--scene", choices=TOY_SCENES, default="toy_l0_4")
    p.add_argument("--speed", type=float, nargs="+", default=[0.15, 0.25])
    p.add_argument("--scale", type=float, nargs="+", default=[1.0, 1.1])
    p.add_argument("--spatial-ttl-s", type=float, default=6.0)
    a = p.parse_args()
    torch.set_num_threads(1)
    print(
        "Static height probe only. No actor, foot motion, contact or success measurement."
    )
    print(f"Layout {a.layout_seed}, memory TTL {a.spatial_ttl_s:g} s")
    print("toy\tm/s\todom_scale\tx_m\ty_m\ttrue_mm\tmemory_mm\tsupport")
    for speed in a.speed:
        for r in probe(a.scene, a.layout_seed, speed, a.scale, a.spatial_ttl_s):
            mm = (
                "unknown"
                if r["memory_height"] is None
                else f"{1000 * r['memory_height']:.1f}"
            )
            print(
                f"{r['toy']}\t{speed:g}\t{r['scale']:g}\t{r['x']:.3f}\t{r['y']:.3f}\t{1000 * r['height']:.1f}\t{mm}\t{r['support']:.3f}"
            )


if __name__ == "__main__":
    main()
