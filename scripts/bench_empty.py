"""Measure terrain targets and body/foot gaps only. This is not a training step."""

import argparse
import time
from statistics import median

import torch

from long_t1.isaac.foothold import HeightIndex, ToySignals
from long_t1.isaac.task import ground_clearance, terrain_targets
from long_t1.isaac.toy_world import TOY_COUNTS, toy_courses


def fixture(n, device, stage=0):
    _, boxes, _ = toy_courses("staged_curriculum", 2026)
    courses = torch.from_numpy(boxes)
    lookup = HeightIndex(courses, device)
    levels = torch.full((n,), len(TOY_COUNTS) + stage, device=device, dtype=torch.long)
    dense = courses.to(device)[levels]
    signals = ToySignals(n, device, {})
    gen = torch.Generator(device=device).manual_seed(2026)
    pos = torch.rand((n, 3), generator=gen, device=device) * pos_scale(device)
    yaw = torch.rand(n, generator=gen, device=device)
    feet = pos[:, None, :] + torch.rand((n, 4, 3), generator=gen, device=device) - 0.5

    def run(fast):
        active = dense[:, :0] if fast else dense
        query = None if fast else lambda xy: lookup.height(levels, xy)
        targets = terrain_targets(active, pos, yaw, feet, 0.418, lookup=query)
        # Charge the fast path for materialization at the observation boundary.
        return (
            *(t.contiguous() for t in targets.values()),
            *ground_clearance(active, pos, feet),
            signals.clearance(feet, active),
        )

    return run


def pos_scale(device):
    return torch.tensor((3.27, 0.5, 0.6), device=device)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pairs", type=int, default=9)
    args = parser.parse_args()
    if args.pairs < 1 or args.num_envs < 1:
        parser.error("positive --num-envs and --pairs required")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    run = fixture(args.num_envs, device)
    for a, b in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    timings = [[], []]
    for i in range(-3, args.pairs):
        for fast in (bool(i % 2), not i % 2):
            sync()
            start = time.perf_counter()
            run(fast)
            sync()
            if i >= 0:
                timings[fast].append(1000 * (time.perf_counter() - start))
    old, new = map(median, timings)
    print(
        f"terrain+gaps only  device={device} envs={args.num_envs} paired={args.pairs} "
        f"median_ms={old:.4f} -> {new:.4f}  exact=True"
    )


if __name__ == "__main__":
    main()
