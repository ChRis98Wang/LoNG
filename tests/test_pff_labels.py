"""CPU tests for the packed PFF candidate labels and masked BCE."""

import math

import pytest
import torch
from long_t1.isaac.pff_labels import PFFLabels, field_loss
from long_t1.isaac.placement_labels import PlacementLabels
from long_t1.phase import PhaseConfig
from torch.nn import functional as F


def query(n):
    feet = torch.zeros(n, 4, 3)
    feet[..., 2] = torch.tensor([0.022, 0.022, 0.070, 0.070])
    return (
        torch.zeros(n, dtype=torch.long),
        torch.zeros(n, 3),
        torch.zeros(n),
        feet,
        torch.zeros(n, 4, 25, 2),
        torch.zeros(n, 2),
    )


@pytest.mark.parametrize("width", [0, 96])
def test_empty_course_including_swing_is_finite(width):
    boxes = torch.zeros(1, width, 5)
    boxes[..., :4] = 1000
    labels = PFFLabels(boxes, "cpu", PhaseConfig())
    args = query(2)
    args[3][..., 0] = -0.25
    args[4][:, :, 0] = 5.0
    args[5][:] = 1.0
    out = labels(*args)
    assert out.shape == (2, 250)
    assert torch.equal(out, torch.zeros_like(out))


def test_common_masks_standing_and_height_sensitive_swing():
    boxes = torch.zeros(3, 96, 5)
    boxes[0, 0] = torch.tensor([0, 0, 0.035, 0.04, 0.067])
    boxes[1, 0] = torch.tensor([0, 0, 0.035, 0.04, 0.025])
    boxes[2, :, :4] = 1.0
    args = query(4)
    levels, _, _, feet, candidates, speed = args
    levels[:] = torch.tensor([0, 2, 1, 0])
    feet[..., 0] = -0.3
    candidates[..., 0, 0] = 0.3
    candidates[..., 1, 0] = -0.057
    candidates.requires_grad_()
    speed.requires_grad_()
    old = PlacementLabels(boxes, "cpu", "swing")(*args[:-1])
    provider = PFFLabels(boxes, "cpu", PhaseConfig())
    reference, out = provider.both(*args)
    torch.testing.assert_close(reference, old, atol=0, rtol=0)
    torch.testing.assert_close(provider(*args), out, atol=0, rtol=0)
    assert not out.requires_grad
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1
    assert not out[1].any()
    land, swing, roll = out.split((100, 100, 50), -1)
    torch.testing.assert_close(land, old[..., 0].flatten(1), rtol=0, atol=0)
    torch.testing.assert_close(swing, old[..., 2].flatten(1), rtol=0, atol=0)
    torch.testing.assert_close(roll, land[:, 50:], rtol=0, atol=0)
    assert swing[:, 0].tolist() == [1, 0, 0, 1]
    assert (swing >= land).all()


def test_body_velocity_rotates_into_lane_and_crossing_beats_endpoint():
    # Start and end are clear. RL passes through the toy, while RR passes to its side.
    boxes = torch.tensor([[[1.2, 0.0, 0.04, 0.04, 0.06]]])
    args = query(4)
    _, pos, yaw, _, candidates, speed = args
    pos[:, 0] = 1.0
    yaw[:] = torch.tensor([0, math.pi / 2, -math.pi / 2, 0])
    candidates[0, 3, :, 1] = 0.15
    candidates[1:3, 3, :, 0] = 0.15
    speed[:] = torch.tensor([[0.8, 0], [0, -0.8], [0, 0.8], [-0.8, 0]])
    out = PFFLabels(boxes, "cpu", PhaseConfig(duty=0.5, frequency_hz=1.0))(*args)
    land, _, roll = out.split((100, 100, 50), -1)
    assert not land.any()
    assert (roll[:3, :25] == 1).all()
    assert not roll[:, 25:].any() and not roll[3].any()


def test_per_wheel_support_time_and_subcell_interpolation():
    # Wheel radius 70 mm and toy half-length 10 mm put the boundary at X=40 mm.
    # At 0.1 m/s, duty 0.4 reaches the boundary while duty 0.2 falls short.
    boxes = torch.tensor([[[0.12, 0, 0.01, 0.02, 0.07]]])
    args = query(1)
    args[-1][:, 0] = 0.1
    args[-2][0, 2, 0, 0] = 0.001
    cfg = PhaseConfig(duty=(0.6, 0.6, 0.4, 0.2), frequency_hz=1.0)
    out = PFFLabels(boxes, "cpu", cfg)(*args)
    assert out[0, 200].item() == pytest.approx(0.55, abs=0.003)
    assert out[0, 201].item() == pytest.approx(0.50, abs=0.003)
    assert not out[0, 225:].any()


def test_loss_uses_equal_task_weight_and_mixed_scene_scaling():
    rng = torch.Generator().manual_seed(321)
    pred = torch.randn(3, 4, 250, generator=rng, requires_grad=True)
    target = torch.rand(3, 4, 250, generator=rng)
    valid = torch.zeros(3, 4, dtype=torch.bool)
    valid[0, 0] = valid[2, 1] = True
    actual, stats = field_loss(pred, target, valid=valid)
    heads = zip(pred[valid].split((100, 100, 50), -1), target[valid].split((100, 100, 50), -1), strict=True)
    expected = torch.stack([F.binary_cross_entropy_with_logits(a, b) for a, b in heads]).mean()
    torch.testing.assert_close(actual, expected / 6)
    torch.testing.assert_close(field_loss(pred[valid], target[valid])[0], expected)
    assert stats["pff_valid_fraction"].item() == pytest.approx(1 / 6)
    assert not any(metric.requires_grad for metric in stats.values())
    roll = (pred.detach()[valid][:, -50:].sigmoid() - target[valid][:, -50:]).square().mean()
    torch.testing.assert_close(stats["pff_roll_brier"], roll)
    actual.backward()
    assert not pred.grad[~valid].any()
    assert all(g.abs().sum() > 0 for g in pred.grad[valid].split((100, 100, 50), -1))


def test_all_masked_is_finite_and_backpropagates_zero():
    pred = torch.zeros(2, 250, requires_grad=True)
    target = torch.ones_like(pred)
    loss, stats = field_loss(pred, target, valid=torch.zeros(2, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0 and not pred.grad.any()
    assert all(value.item() == 0 for value in stats.values())
    with pytest.raises(ValueError, match="valid flag"):
        field_loss(pred, target, valid=torch.ones(2, 1))
    with pytest.raises(ValueError, match="250"):
        field_loss(pred[:, :200], target[:, :200])
