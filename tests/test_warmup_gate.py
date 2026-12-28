"""Held-out denominators and disjoint release windows for Precision warm-up."""

import json

import pytest
import torch

from long_t1.isaac.warmup_gate import (
    MIN_UPDATES,
    WINDOW,
    Gate,
    binary_stats,
    geometry_stats,
    qualifies,
)


def geometry():
    # Every foot has 23 feasible cells, one blocked path and one small gap.
    labels = torch.zeros(2, 3, 4, 25, 3)
    labels[..., 1] = 0.04
    labels[..., 0, 1] = 0.005
    labels[..., 1, 2] = 1.0
    raw = torch.cat(
        (
            (labels[..., 1] / 0.08).atanh(),
            labels[..., 2].logit(eps=1e-4),
        ),
        dim=-1,
    )
    evidence = torch.ones(2, 3, 4, 25, 2)
    return raw, labels, evidence


def binary():
    labels = torch.zeros(2, 4, 4)
    labels[:, 0, 0] = 1
    labels[:, 1, 0] = -1
    return torch.where(labels == 1, 5.0, -5.0), labels


def good_stats(kind):
    if kind == "geometry":
        return geometry_stats(*geometry())
    return binary_stats(*binary())


def advance(gate, stats, k):
    for _ in range(k):
        assert not gate.update(stats, gate.iteration + 1)


@pytest.mark.parametrize("kind", MIN_UPDATES)
def test_promotion_needs_two_complete_windows_after_minimum_updates(kind):
    gate = Gate(kind)
    good = good_stats(kind)
    advance(gate, good, MIN_UPDATES[kind] - 1)
    assert not gate.windows and gate.pending == WINDOW - 1
    assert not gate.update(good, gate.iteration + 1)
    assert gate.windows == 1 and not gate.preview()
    advance(gate, good, WINDOW - 1)
    assert gate.update(good, gate.iteration + 1)
    assert gate.windows == 2 and gate.passed
    saved = json.loads(json.dumps(gate.snapshot(), allow_nan=False))
    assert qualifies(kind, saved["last"])
    assert saved["last"]["iterations"] == WINDOW
    assert not gate.update(good, gate.iteration + 1)
    assert gate.snapshot() == saved
    for key in saved["last"]:
        corrupted = dict(saved["last"], **{key: float("nan")})
        assert not qualifies(kind, corrupted), key
    assert not qualifies(kind, dict(saved["last"], iterations=WINDOW - 1))
    assert not qualifies(kind, dict(saved["last"], updates=MIN_UPDATES[kind] - 1))
    assert not qualifies(kind, dict(saved["last"], positive=1))
    assert not qualifies(kind, dict(saved["last"], negative=1))


@pytest.mark.parametrize("kind", MIN_UPDATES)
def test_no_clock_shortcut_duplicate_rollout_or_smoke_release(kind):
    gate = Gate(kind)
    good = good_stats(kind)
    for i in range(1, 2 * WINDOW + 1):
        assert not gate.update(good, 100 * i)
    assert gate.windows == 0
    with pytest.raises(ValueError, match="increase"):
        gate.update(good, gate.iteration)
    assert gate.updates == 2 * WINDOW
    gate = Gate(kind, smoke=True)
    advance(gate, good, MIN_UPDATES[kind] + 2 * WINDOW)
    assert not gate.snapshot()["passed"]


@pytest.mark.parametrize(
    "mode", ["unsafe", "safe", "blind", "front_only", "single_class"]
)
def test_geometry_rejects_collapsed_or_unobserved_predictions(mode):
    raw, labels, evidence = geometry()
    if mode == "unsafe":
        raw.fill_(0)
    elif mode == "safe":
        raw[..., :25] = 2
        raw[..., 25:] = -8
    elif mode == "blind":
        evidence[..., 1] = 0
    elif mode == "front_only":
        evidence[:, :, 2:, :, 1] = 0
    else:
        labels[..., 0, 1], labels[..., 1, 2] = 0.04, 0
    gate = Gate("geometry")
    advance(gate, geometry_stats(raw, labels, evidence), 200)
    assert not gate.windows
    if mode == "blind":
        assert gate.preview()["known"] == 0 and gate.preview()["brier"] is None
    if mode == "front_only":
        assert gate.last["known"] == 0.5 and gate.last["rear_known"] == 0


def test_geometry_uses_only_supported_cells_including_rear():
    raw, labels, evidence = geometry()
    evidence[0, :, :, :, 1] = 0
    raw[0] = 0
    stats = geometry_stats(raw.requires_grad_(), labels, evidence)
    assert not stats.requires_grad
    torch.testing.assert_close(
        stats,
        sum(
            geometry_stats(*pieces)
            for pieces in zip(
                raw.split(1), labels.split(1), evidence.split(1), strict=True
            )
        ),
    )
    gate = Gate("geometry")
    gate.update(stats, 1)
    metrics = gate.preview()
    assert metrics["known"] == metrics["rear_known"] == 0.5
    assert metrics["positive"] == 24 and metrics["negative"] == 276
    assert metrics["brier"] < 1e-6 and metrics["gap_mae_mm"] < 1e-4
    assert metrics["safe_recall"] == metrics["unsafe_recall"] == 1


def test_rare_warning_samples_use_joint_counts_without_pseudo_negatives():
    gate = Gate("lead")
    logits, labels = binary()
    sparse = torch.full_like(labels, -1)
    advance(gate, binary_stats(logits, sparse), 100)
    assert gate.preview()["brier"] is None and gate.preview()["rate"] is None
    zeros = torch.zeros_like(labels)
    advance(gate, binary_stats(logits, zeros), 60)
    assert not gate.windows and gate.preview()["skill"] is None
    # Positive event count is two per rollout. The first 15 rollouts
    # are insufficient even though the minimum iteration count is met.
    good = binary_stats(logits, labels)
    advance(gate, good, 15)
    assert not gate.last
    advance(gate, good, 1)
    assert gate.last["positive"] == 32
    assert gate.last["negative"] == 60 * 32 + 16 * 28
    assert gate.last["iterations"] == 176
    assert gate.last["rate"] == pytest.approx(32 / (60 * 32 + 16 * 30))


def test_binary_metrics_ignore_censored_labels_and_check_calibration():
    logits, labels = binary()
    stats = binary_stats(logits.requires_grad_(), labels)
    assert not stats.requires_grad
    torch.testing.assert_close(
        stats,
        sum(
            binary_stats(x, y)
            for x, y in zip(logits.split(1), labels.split(1), strict=True)
        ),
    )
    gate = Gate("event")
    advance(gate, stats, 150)
    assert gate.windows == 1
    row = gate.last
    assert row["positive"] == 2 * WINDOW and row["negative"] == 28 * WINDOW
    assert row["rate"] == pytest.approx(2 / 30)
    assert row["skill"] > 0.99 and row["lift"] > 14
    assert not qualifies("event", dict(row, predicted=0.25))
    assert not qualifies("event", dict(row, lift=1.24))
    assert not qualifies("event", dict(row, skill=0.5))
    with torch.no_grad():
        logits.fill_(torch.logit(torch.tensor(2 / 30)))
    advance(gate, binary_stats(logits, labels), WINDOW)
    assert not gate.windows and gate.last["lift"] == pytest.approx(1.0)
    advance(gate, stats, WINDOW)
    assert gate.windows == 1 and not gate.passed


def test_corrupt_labels_or_logits_fail_closed():
    raw, labels, evidence = geometry()
    raw[0, 0, 0, 1] = float("inf")
    with pytest.raises(ValueError, match="Invalid held-out"):
        advance(Gate("geometry"), geometry_stats(raw, labels, evidence), WINDOW)
    x, y = binary()
    y[0, 0, 0] = 2
    with pytest.raises(ValueError, match="Invalid held-out"):
        advance(Gate("lead"), binary_stats(x, y), WINDOW)
    with pytest.raises(ValueError, match="matched"):
        binary_stats(x, y[:, :1])
    with pytest.raises(ValueError, match="geometry"):
        geometry_stats(raw, labels[:, :1], evidence)
