"""Optional Park-only teacher. No action blending or teacher state."""

import math

import torch
import torch.nn.functional as F

from .clock_gait import LIFT_M


def ik_schedule(*, smoke=False):
    """One-based Park iterations. The smoke test exercises on, decay and off."""
    return {"peak": 0.5, "hold": 1 if smoke else 100, "end": 3 if smoke else 600}


def weight_at(plan, iteration, phase):
    if phase not in ("walk", "brake", "full") or iteration < 1:
        raise ValueError("Expected a Park phase and a one-based iteration")
    if phase == "full" or iteration >= plan["end"]:
        return 0.0
    if iteration <= plan["hold"]:
        return plan["peak"]
    t = (iteration - plan["hold"]) / (plan["end"] - plan["hold"])
    return plan["peak"] * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def prepare(model, obs, weight):
    """Solve once per rollout from the exact phase seen by the actor."""
    if weight == 0:
        return None
    if (
        not 0 < weight <= 1
        or getattr(model, "precision_stage", None) != "park"
        or model.clock_gait is None
    ):
        raise ValueError("IK guidance requires the Park clock actor")
    from .clock_ik import ik_targets

    gait = model.clock_gait(obs["goal"], obs["foot_condition"][..., 12:20])
    stroke = gait[..., 4:].unflatten(-1, (4, 3))
    stroke_m = stroke * stroke.new_tensor([0.05, 0.05, LIFT_M])
    ref, valid = ik_targets(stroke_m, model.placement.home, model.placement.scale)
    return weight, ref, valid


def imitation_loss(mean, reference, valid):
    """Equal sample weights across ranks. Invalid legs have zero contribution."""
    error = F.smooth_l1_loss(mean, reference.detach(), reduction="none", beta=0.2)
    per_leg = error.unflatten(-1, (4, 3)).mean(-1)
    return per_leg.masked_fill(~valid, 0.0).mean()
