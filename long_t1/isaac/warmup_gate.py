"""Readiness on held-out toy lanes. No label in this module is an actor input.

A window contains full, distinct validation rollouts. Sample counts are cells
or leg windows, not independent collisions. Sparse windows stay open until both
classes have enough support. A time limit is never a promotion criterion.
"""

import itertools
import math

import torch

from ..placement import MAX_GAP, N_GRID

WINDOW = 25
REQUIRED = 2
MIN_UPDATES = {"geometry": 100, "event": 150, "lead": 150}
MIN_COUNTS = {"geometry": (128, 2048), "event": (32, 512), "lead": (32, 512)}


@torch.no_grad()
def geometry_stats(raw, labels, evidence):
    """Additive sums for known candidates. Reflect the deployed gap/path cuts."""
    if (
        raw.ndim != 4
        or raw.shape[-2:] != (4, 2 * N_GRID)
        or labels.shape != (*raw.shape[:3], N_GRID, 3)
        or evidence.shape != (*raw.shape[:3], N_GRID, 2)
    ):
        raise ValueError("Expected geometry logits, labels and map for [T,V,4,25]")
    endpoint, gap, path = labels.float().unbind(-1)
    margin, swept = raw.float().chunk(2, -1)
    margin = margin.tanh() * MAX_GAP
    swept = swept.sigmoid()
    support = evidence[..., 1]
    invalid = (
        ~torch.isfinite(raw).all()
        | ~torch.isfinite(evidence).all()
        | ~((support >= 0) & (support <= 1)).all()
        | ~((endpoint >= 0) & (endpoint <= 1)).all()
        | ~(gap.abs() <= MAX_GAP + 1e-4).all()
        | ~((path >= 0) & (path <= 1)).all()
    )
    known = support > 0
    feasible = (gap >= 0.010) & (path < 0.35)
    accept = (margin >= 0.010) & (swept < 0.35)
    unsafe, safe = known & ~feasible, known & feasible
    return torch.stack(
        (
            unsafe.sum(),
            safe.sum(),
            ((swept - path).square() * known).sum(),
            gap.new_tensor(gap.numel()),
            known[..., 2:, :].sum(),
            ((margin - gap).abs() * known).sum(),
            (unsafe & ~accept).sum(),
            (safe & accept).sum(),
            invalid,
        )
    ).double()


@torch.no_grad()
def binary_stats(logits, targets):
    """Additive sums for actual executed events or clean K warning windows."""
    if logits.shape != targets.shape or logits.ndim != 3 or logits.shape[-1] != 4:
        raise ValueError("Expected matched per-leg logits and labels [T,V,4]")
    pos, neg = targets == 1, targets == 0
    valid = pos | neg
    invalid = ~torch.isfinite(logits).all() | ~(valid | (targets == -1)).all()
    prob = logits.float().sigmoid()
    return torch.stack(
        (
            pos.sum(),
            neg.sum(),
            ((prob - targets.float()).square() * valid).sum(),
            (prob * valid).sum(),
            (prob * pos).sum(),
            invalid,
        )
    ).double()


def _enough(kind, row):
    positive, negative = MIN_COUNTS[kind]
    return (
        row["iterations"] >= WINDOW
        and row["positive"] >= positive
        and row["negative"] >= negative
    )


def qualifies(kind, last):
    """Also validate persisted metrics before a downstream transfer."""
    if kind not in MIN_COUNTS or not isinstance(last, dict):
        return False
    counts = ("iteration", "updates", "iterations", "positive", "negative")
    if any(type(last.get(key)) is not int for key in counts):
        return False
    if (
        not _enough(kind, last)
        or last["updates"] < MIN_UPDATES[kind]
        or not last["iterations"] <= last["updates"] <= last["iteration"]
    ):
        return False

    def between(key, lo, hi):
        x = last.get(key)
        return type(x) in (int, float) and lo <= x <= hi

    if kind == "geometry":
        return (
            between("known", 0.25, 1)
            and between("rear_known", 0.15, 1)
            and between("gap_mae_mm", 0, 18)
            and between("brier", 0, 0.10)
            and between("safe_recall", 0.70, 1)
            and between("unsafe_recall", 0.30, 1)
        )
    # Rare events: an always-clear model can have low Brier. Demand a better
    # score than predicting this window's prevalence, enrichment and calibration.
    rate = last["positive"] / (last["positive"] + last["negative"])
    baseline = rate * (1 - rate)
    return (
        last.get("rate") == rate
        and between("predicted", 0, 1)
        and abs(last["predicted"] - rate) <= max(0.0005, 0.50 * rate)
        and between("lift", 1.25, 1 / rate)
        and between("brier", 0, baseline)
        and between("skill", 0, 1)
        and last["skill"] > 0
        and math.isclose(last["skill"], 1 - last["brier"] / baseline)
    )


class Gate:
    """Two consecutive qualifying held-out windows. Latch on first passage."""

    def __init__(self, kind, smoke=False):
        if kind not in MIN_UPDATES:
            raise ValueError(f"Unknown warm-up kind {kind!r}")
        self.kind, self.smoke = kind, smoke
        self.iteration = self.updates = self.pending = self.windows = 0
        self.last = {}
        self.consecutive = []
        self.passed = False
        self._totals = None

    def preview(self):
        """Pending-window metrics. Empty windows never borrow previous labels."""
        if self._totals is None:
            return {}
        positive, negative, squared, *extra, invalid = self._totals.tolist()
        if invalid or not all(
            math.isfinite(x) and x >= 0 for x in (positive, negative, squared, *extra)
        ):
            raise ValueError("Invalid held-out warm-up data")
        n = positive + negative
        row = {
            "iteration": self.iteration,
            "updates": self.updates,
            "iterations": self.pending,
            "positive": int(positive),
            "negative": int(negative),
            "brier": squared / n if n else None,
        }
        if self.kind == "geometry":
            total, rear, error, reject, accept = extra
            row.update(
                known=n / total if total else None,
                rear_known=2 * rear / total if total else None,
                gap_mae_mm=1000 * error / n if n else None,
                unsafe_recall=reject / positive if positive else None,
                safe_recall=accept / negative if negative else None,
            )
        else:
            predicted, on_positive = extra
            rate = positive / n if n else None
            row.update(
                rate=rate,
                predicted=predicted / n if n else None,
                lift=(on_positive / positive) / rate if positive else None,
                skill=1 - row["brier"] / (rate * (1 - rate))
                if positive and negative
                else None,
            )
        return row

    def update(self, stats, iteration):
        """Accept one additive stats vector per update, never one per minibatch."""
        if self.passed:
            return False
        if type(iteration) is not int or iteration <= self.iteration:
            raise ValueError("Warm-up iterations must increase")
        if stats.shape != (9 if self.kind == "geometry" else 6,):
            raise ValueError("Wrong held-out warm-up stats shape")
        self.iteration = iteration
        self.updates += 1
        self.pending += 1
        if self._totals is None:
            self._totals = stats.detach().double().clone()
        else:
            self._totals.add_(stats.detach())
        if self.pending < WINDOW:
            return False
        row = self.preview()
        if not _enough(self.kind, row):
            return False
        self.last = row
        self.pending, self._totals = 0, None
        if qualifies(self.kind, row):
            self.consecutive = [*self.consecutive, row][-REQUIRED:]
        else:
            self.consecutive = []
        self.windows = len(self.consecutive)
        self.passed = not self.smoke and self.windows >= REQUIRED
        return self.passed

    def snapshot(self):
        return {
            "kind": self.kind,
            "windows": self.windows,
            "passed": self.passed,
            "pending": self.pending,
            "updates": self.updates,
            "last": dict(self.last),
            "consecutive": [dict(row) for row in self.consecutive],
        }


def verified(kind, gate):
    """Recheck both nonoverlapping windows when importing a warm-up result."""
    if not isinstance(gate, dict):
        return False
    history = gate.get("consecutive")
    if (
        not isinstance(history, list)
        or len(history) != REQUIRED
        or gate.get("kind") != kind
        or gate.get("passed") is not True
        or gate.get("windows") != REQUIRED
        or gate.get("pending") != 0
        or gate.get("last") != history[-1]
        or not all(qualifies(kind, row) for row in history)
        or gate.get("updates") != history[-1]["updates"]
    ):
        return False
    return all(
        a["updates"] + b["iterations"] == b["updates"]
        and a["iteration"] + b["iterations"] <= b["iteration"]
        for a, b in itertools.pairwise(history)
    )
