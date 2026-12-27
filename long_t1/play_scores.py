"""Read the policy scores from the same recurrent step that drives play."""

import torch

from .model import LoNG
from .pff import PFF
from .placement import MAX_GAP, N_GRID


class _PFFTrace:
    """Use the public PFF proposal callback so act handles all packed memory updates."""

    def __init__(self, trace):
        self.trace = trace

    def propose(self, head, obs, raw):
        self.raw = raw
        if self.trace is not None:
            self.trace.propose(head, obs, raw)


def _selected(head, raw):
    # Use the original selector, including its displacement preference and
    # rejection threshold. This reuses logits without re-running any layers.
    _, confidence, index = head.select(raw)
    return index.masked_fill(confidence <= 0, -1)


@torch.no_grad()
def act_with_scores(model, obs, state, trace=None):
    """Return deterministic action, next state, kind, scores and optional indices.

    One environment only. Action and state keep the shapes from model.act().
    Risk reports a [27,20] occupancy probability field. Per-foot heads report
    [4,25] values in lattice order, FL/FR/RL/RR. Clearance is in metres. Swing
    and PFF report maximum predicted component risks, not union probabilities.
    Indices denote proposed candidates (-1 for abstention), not executed steps.
    A past lock and a current lattice have different origins, so locked actors
    return no index. Their scores are current predictions before eligibility masks.
    """
    if state.ndim != 3 or state.size(1) != 1 or obs["proprio"].size(0) != 1:
        raise ValueError("play requires exactly one environment")
    if isinstance(model, PFF):
        capture = _PFFTrace(trace)
        mean, new = model.act(obs, state, placement_trace=capture)
        raw = capture.raw[0]
        land, swing, roll = raw.sigmoid().split((100, 100, 50))
        feet = torch.maximum(land, swing).reshape(4, N_GRID)
        rear = torch.maximum(feet[2:], roll.reshape(2, N_GRID))
        return mean, new, "pff15", torch.cat((feet[:2], rear)), _selected(model, raw)
    if not isinstance(model, LoNG):
        mean, new = (
            model.act(obs, state)
            if trace is None
            else model.act(obs, state, placement_trace=trace)
        )
        return mean, new, "none", None, None

    if model.locked and state.size(0) not in (3, 9):
        raise ValueError(
            "locked control requires a lock row; use initial_actor_state()"
        )
    done = state.new_zeros((1, 1), dtype=torch.bool)
    mean, new, _, _, risk, placement, _ = model._actor(obs, state, done, trace=trace)
    if risk is not None:
        return mean[0], new, "risk", risk[0, 0].sigmoid(), None
    head = model.placement
    if placement is None or head.method not in ("probability", "swing", "clearance"):
        return mean[0], new, "none", None, None
    raw = placement[0, 0]
    if getattr(head, "event", None) is not None:
        # Executed-event estimates at current candidates, before safety masks.
        return mean[0], new, "probability", raw[..., 2 * N_GRID:].sigmoid(), None
    if head.method == "clearance":
        if getattr(head, "whole_leg", False) and head.local is None:
            return mean[0], new, "none", None, None  # Command-only diagnostic.
        scores = MAX_GAP * raw[..., :N_GRID].tanh()
    elif head.method == "swing":
        land, swing = raw.sigmoid().split(N_GRID, -1)
        scores = torch.maximum(land, swing)
    else:
        scores = raw.sigmoid()
    selected = None if model.locked else _selected(head, raw)
    return mean[0], new, head.method, scores, selected
