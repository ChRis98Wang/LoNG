"""Check the K clean-prefix warning independently of simulator and PPO."""

import math

import pytest
import torch

from long_t1.k_lead import lead_loss, lead_targets


def rollout(ticks=6, lanes=1):
    done = torch.zeros(ticks, lanes, dtype=torch.bool)
    return torch.zeros(ticks, lanes, 4), done, torch.ones_like(done)


def test_thresholds_and_quiet_prefix_are_leg_specific():
    peaks, done, toy = rollout()
    peaks[0, 0] = torch.tensor([0.5, 0.51, 0.0, 0.0])
    peaks[4, 0] = torch.tensor([60.01, 95.0, 60.0, 2.0])
    peaks[5, 0, 3] = 63.0
    labels = lead_targets(peaks.requires_grad_(), done, toy)
    assert labels.shape == peaks.shape and labels.dtype == torch.float32
    assert not labels.requires_grad
    assert labels[0, 0].tolist() == [1, -1, 0, 1]
    # Even a hit at t+4 cannot complete a truncated, nonterminal window.
    assert (labels[1:] == -1).all()


def test_terminal_transition_is_measured_and_reset_never_leaks():
    peaks, done, toy = rollout(lanes=4)
    done[3, 0] = True
    done[4, 1:3] = True
    done[5, 3] = True
    peaks[4, 1, 0] = 90
    peaks[5, :, 1] = 90
    toy[5, 2] = False
    labels = lead_targets(peaks, done, toy)
    assert labels[0].tolist() == [
        [-1, -1, -1, -1],  # reset during the prefix
        [1, 0, 0, 0],  # ignore the hit by leg 1 of the next episode
        [0, 0, 0, 0],  # terminal t+4 followed by a different scene
        [0, 1, 0, 0],  # hit on terminal t+5
    ]
    assert labels[1, 3].tolist() == [0, 1, 0, 0]
    assert (labels[1, :3] == -1).all()


def test_terminal_t4_at_rollout_end_and_short_batches():
    for n in (0, 1, 4):
        peaks, done, toy = rollout(n)
        assert (lead_targets(peaks, done, toy) == -1).all()
    peaks, done, toy = rollout(5, 2)
    peaks[4, :, 2] = 61
    done[4, 0] = True
    labels = lead_targets(peaks, done, toy)
    assert labels[0, 0].tolist() == [0, 0, 1, 0]
    assert (labels[:, 1] == -1).all()


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf")])
def test_invalid_transition_or_empty_scene_excludes_whole_window(bad):
    peaks, done, toy = rollout(lanes=6)
    peaks[5, :, 3] = 63
    peaks[1, 0, 2] = peaks[4, 1, 2] = peaks[5, 2, 2] = bad
    toy[2, 3] = toy[4, 4] = toy[5, 5] = False
    assert (lead_targets(peaks, done, toy) == -1).all()


def test_overlapping_leg_windows_not_repeated_ongoing_hits():
    peaks, done, toy = rollout(13)
    peaks[5:8, 0, 0] = 80.0
    result = lead_targets(peaks, done, toy)
    # Two decisions can warn of the same onset. Subsequent windows see contact
    # during the quiet prefix. Only the other three legs remain eligible.
    assert result[:8, 0, 0].tolist() == [1, 1, -1, -1, -1, -1, -1, -1]
    assert (result[:8, 0, 1:] == 0).all()
    assert (result[8:] == -1).all()


def test_loss_matches_k_weighted_log_loss_and_masks_gradients():
    logits = torch.tensor(
        [[[0.4, -0.3, float("nan"), 20.0]]], dtype=torch.float64, requires_grad=True
    )
    labels = torch.tensor([[[1.0, 0.0, -1.0, -1.0]]])
    loss = lead_loss(logits, labels)
    p, q = logits.detach().sigmoid()[0, 0, :2].tolist()
    positive = 8 * (math.log1p(7 * p) - math.log(p) - math.log(8))
    negative = math.log1p(7 * q) - math.log1p(-q)
    assert loss.item() == pytest.approx((positive + negative) / 2)
    loss.backward()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 0, 1]
    assert logits.grad[0, 0, 2:].tolist() == [0, 0]


def test_unshifted_probability_is_optimal_at_empirical_base_rate():
    shared = torch.tensor(math.log(1 / 99), dtype=torch.float64, requires_grad=True)
    labels = torch.zeros(5, 5, 4)
    labels[0, 0, 0] = 1
    lead_loss(shared.expand_as(labels), labels).backward()
    assert shared.sigmoid().item() == pytest.approx(0.01)
    assert shared.grad.item() == pytest.approx(0.0, abs=1e-12)


def test_empty_mask_is_finite_differentiable_zero():
    logits = torch.full((5, 2, 4), float("nan"), requires_grad=True)
    labels = torch.full_like(logits, -1)
    loss = lead_loss(logits, labels)
    assert loss.ndim == 0 and loss.item() == 0.0
    loss.backward()
    assert (logits.grad == 0).all()


def test_bad_shapes_and_flag_types_fail_closed():
    peaks, done, toy = rollout()
    with pytest.raises(ValueError):
        lead_targets(peaks[..., :3], done, toy)
    with pytest.raises(ValueError):
        lead_targets(peaks, done.to(torch.int8), toy)
    with pytest.raises(ValueError):
        lead_targets(peaks, done, toy[:, 0])
    with pytest.raises(ValueError):
        lead_loss(peaks, peaks[0])
