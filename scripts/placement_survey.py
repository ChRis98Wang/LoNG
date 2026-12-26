"""Reproducible static accessibility survey. No policy, physics or observed collision rates."""

import argparse
import json

import torch

from long_t1.isaac.placement_labels import PlacementLabels
from long_t1.isaac.toy_world import TOY_SCENES, toy_courses
from long_t1.placement import Lattice


@torch.no_grad()
def survey(scene, seeds):
    """Sweep straight hypothetical poses across the corridor, facing along X."""
    lattice = Lattice()
    samples = torch.cartesian_prod(torch.linspace(0.5, 2.75, 91), torch.linspace(-0.2, 0.2, 9))
    n = len(samples)
    pos = torch.cat((samples, torch.full((n, 1), 0.4)), -1)
    proprio, goal = torch.zeros(n, 47), torch.zeros(n, 5)
    proprio[:, 0], goal[:, 0] = 0.2, 1.0
    candidates = lattice(proprio, goal)
    feet = pos[:, None, :].expand(-1, 4, -1).clone()
    feet[..., :2] += lattice.neutral
    feet[..., 2] = torch.tensor([0.022, 0.022, 0.070, 0.070])
    # A representative swing begins 5 cm behind neutral on the floor.
    feet[..., 0] -= 0.05
    results = []
    valid_starts = []
    for seed in seeds:
        boxes = torch.from_numpy(toy_courses(scene, seed)[1])
        labeler = PlacementLabels(boxes, "cpu", "swing")
        labels = labeler(torch.zeros(n, dtype=torch.long), pos, torch.zeros(n), feet, candidates)
        start = (feet[..., :2] - pos[:, None, :2]).unsqueeze(2)
        initial = labeler(torch.zeros(n, dtype=torch.long), pos, torch.zeros(n), feet, start)
        valid_starts.append(initial[..., 0, 1] >= 0.01)
        _, has_safe = lattice.reference_index(labels)
        safe = (labels[..., 0] <= 0.10) & (labels[..., 1] >= 0.01)
        clear_path = safe & (labels[..., 2] <= 0.10)
        results.append(torch.stack((safe[..., 12], has_safe, clear_path.any(-1)), -1))
    counts = torch.cat(results).float()
    valid = torch.cat(valid_starts)
    scores = {"nominal_safe": 0, "any_safe": 1, "any_safe_with_clear_swing": 2}
    return {
        "scene": scene,
        "seeds": list(seeds),
        "poses": len(counts),
        "all_four_have_candidates": counts[..., 1].bool().all(-1).float().mean().item(),
        **{
            group: {
                "clear_starts": len(values),
                **{
                    key: values[..., col].mean().item() if len(values) else None
                    for key, col in scores.items()
                },
            }
            for group, values in (
                ("front", counts[:, :2][valid[:, :2]]),
                ("rear", counts[:, 2:][valid[:, 2:]]),
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=TOY_SCENES, default="toy_l11_96")
    parser.add_argument("--seeds", type=int, nargs="+", default=[9481, 9482, 9483])
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(survey(args.scene, args.seeds), indent=2))
