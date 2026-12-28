"""Training-only early warning for hard per-leg residual impacts on toy lanes.

These loads exclude floor contact but do not identify a collision partner.

Adapted from ChRis98Wang/toy e4b1ac0, t1/lead_warning.py (clean v2).
At 50 Hz, peak_n[t] is measured after issuing action t. Neither the future
eligibility mask nor the measured peaks belong in the actor observation.
"""

import math

import torch
from torch.nn import functional as F

QUIET_N = 0.5
HARD_N = 60.0
POSITIVE_WEIGHT = 8.0


@torch.no_grad()
def lead_targets(
    peak_n: torch.Tensor, done: torch.Tensor, toy_mask: torch.Tensor
) -> torch.Tensor:
    """Label [T,B,4] leg windows as hard (1), quiet or soft (0), or excluded (-1).

    Each leg must be quiet through t..t+3. Its first impact above 60 N at
    t+4 or t+5 lies in [80,120) ms. A terminal t+4 closes the observation
    immediately. A nonterminal t+4 with no t+5 is censored even on a hit.
    Flags describe the executed transition, including its terminal sample.
    """
    if peak_n.ndim != 3 or peak_n.shape[-1] != 4:
        raise ValueError("Expected per-leg impact peaks [T,B,4]")
    if any(
        flag.shape != peak_n.shape[:2] or flag.dtype != torch.bool
        for flag in (done, toy_mask)
    ):
        raise ValueError("Expected boolean done and toy_mask [T,B]")

    labels = torch.full_like(peak_n, -1.0, dtype=torch.float32)
    if peak_n.shape[0] < 5:
        return labels

    # A corrupt sensor row invalidates the transition for all legs. Real
    # contact on one leg only disqualifies that leg's quiet prefix.
    valid = toy_mask & (torch.isfinite(peak_n) & (peak_n >= 0)).all(-1)
    alive = (valid[:-1] & ~done[:-1]).unfold(0, 4, 1).all(-1)
    quiet = (peak_n[:-1] <= QUIET_N).unfold(0, 4, 1).all(-1)

    terminal = done[4:]
    complete = valid[4:] & (terminal | F.pad(valid[5:], (0, 0, 0, 1)))
    hard = peak_n[4:] > HARD_N
    later = F.pad(hard[1:], (0, 0, 0, 0, 0, 1))
    hit = hard | (~terminal[..., None] & later)
    eligible = (alive & complete)[..., None] & quiet
    labels[:-4] = torch.where(eligible, hit.float(), -1.0)
    return labels


def lead_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """K's masked BCE, averaged over valid leg windows, including negatives.

    Upweight positives by 8 and add log(8) only during training. The offset
    cancels the weighted optimum's log-odds shift, so inference uses the
    unshifted logits.sigmoid(). An empty mask returns a differentiable zero.
    """
    if logits.shape != labels.shape:
        raise ValueError("Expected matching per-leg warning logits and labels")
    valid = (labels == 0) | (labels == 1)
    scores = logits.masked_fill(~valid, 0.0)
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    target = (labels == 1).to(scores.dtype)
    weight = torch.where(valid, 1.0 + (POSITIVE_WEIGHT - 1.0) * target, 0.0)
    total = F.binary_cross_entropy_with_logits(
        scores + math.log(POSITIVE_WEIGHT), target, weight=weight, reduction="sum"
    )
    return total / valid.sum().clamp_min(1)
