"""CPU geometry and coordinate-frame checks, independent of Isaac Lab."""

import math

import pytest
import torch

from long_t1.isaac.placement_labels import PlacementLabels


def scene(*rows):
    boxes = torch.zeros(len(rows), 96, 5)
    for i, row in enumerate(rows):
        if row:
            boxes[i, : len(row)] = torch.tensor(row)
    return boxes


def query(n):
    feet = torch.zeros(n, 4, 3)
    feet[:, :, 2] = torch.tensor([0.022, 0.022, 0.07, 0.07])
    return torch.arange(n), torch.zeros(n, 3), torch.zeros(n), feet, torch.zeros(n, 4, 25, 2)


@pytest.mark.parametrize("method", ["probability", "clearance", "direct", "swing"])
def test_empty_lane_clipping_and_no_gradient(method):
    boxes = scene([], [[0, 0, 0.20, 0.20, 0.05]])
    boxes[0, :, :4] = 1000  # height-zero padding must have no effect on storage or labels
    labels = PlacementLabels(boxes, "cpu", method)
    levels, pos, yaw, feet, candidates = query(2)
    candidates[:, :, 1] = torch.tensor([20.0, -20.0])
    out = labels(levels, pos, yaw, feet, candidates.requires_grad_())
    assert out.shape == (2, 4, 25, 3 if method == "swing" else 2)
    assert not out.requires_grad and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0, :, :, :2], torch.tensor([0.0, 0.08]).expand(4, 25, 2))
    torch.testing.assert_close(out[1, :, 0, :2], torch.tensor([1.0, -0.08]).expand(4, 2))
    torch.testing.assert_close(out[1, :, 1, :2], torch.tensor([0.0, 0.08]).expand(4, 2))


def test_uniform_jitter_and_height_dependent_reach():
    heights = (0.005, 0.025, 0.067)
    boxes = scene(*([[0, 0, 0.05, 0.04, h]] for h in heights))
    labels = PlacementLabels(boxes, "cpu", "probability")
    levels, pos, yaw, feet, candidates = query(3)
    # A straight edge with a +/-10 mm uniform perturbation has a linear ramp.
    offsets = torch.tensor([-0.012, -0.005, 0, 0.005, 0.012])
    for i, h in enumerate(heights):
        for j, r in enumerate((0.022, 0.022, 0.07, 0.07)):
            reach = math.sqrt(r**2 - max(0.0, r - h) ** 2)
            candidates[i, j, :5, 0] = 0.05 + reach + offsets
        candidates[i, 2:, 5:10, 1] = 0.04 + 0.015 + offsets
    out = labels(levels, pos, yaw, feet, candidates)
    target = torch.stack(((0.5 - offsets / 0.02).clamp(0, 1), offsets), -1)
    for sample in (out[:, :, :5], out[:, 2:, 5:10]):
        torch.testing.assert_close(sample[..., 0], target[:, 0].expand_as(sample[..., 0]), atol=0.005, rtol=0)
        torch.testing.assert_close(sample[..., 1], target[:, 1].expand_as(sample[..., 1]), atol=2e-5, rtol=0)


def test_union_probability_matches_independent_dense_intersection_count():
    # Adjacent toys produce overlapping foot collision regions. Compare against
    # direct 3D intersection tests over 40,000 independent deterministic offsets.
    boxes = scene([[0, 0, 0.05, 0.05, 0.033], [0.13, 0.01, 0.05, 0.035, 0.055]])
    labels = PlacementLabels(boxes, "cpu", "direct")
    levels, pos, yaw, feet, candidates = query(1)
    points = torch.tensor([[0.068, 0.064], [0.064, 0.066], [0.055, 0.07], [0.115, 0.062]])
    candidates[:, :, :4] = points
    actual = labels(levels, pos, yaw, feet, candidates)[0, :, :4]
    jitter = (torch.arange(200) + 0.5) * 0.0001 - 0.01
    probes = points[:, None, :] + torch.cartesian_prod(jitter, jitter)
    front = torch.zeros(probes.shape[:2], dtype=torch.bool)
    rear = torch.zeros_like(front)
    for x, y, hx, hy, h in boxes[0, :2]:
        dx = ((probes[..., 0] - x).abs() - hx).clamp_min(0)
        dy = ((probes[..., 1] - y).abs() - hy).clamp_min(0)
        front |= dx.square() + dy.square() + (0.022 - h).clamp_min(0).square() <= 0.022**2
        rear |= (dy <= 0.015) & (dx.square() + (0.07 - h).clamp_min(0).square() <= 0.07**2)
    expected = torch.stack([front, front, rear, rear]).float().mean(-1)
    torch.testing.assert_close(actual[..., 0], expected, atol=0.02, rtol=0)


def test_lane_coordinates_follow_body_yaw_and_level_ids():
    boxes = scene([[1.0, 0.5, 0.045, 0.04, 0.05]], [[-2.0, 0.1, 0.05, 0.04, 0.04]])
    labels = PlacementLabels(boxes, "cpu", "clearance")
    _, pos, yaw, feet, candidates = query(3)
    levels = torch.tensor([1, 0, 1])
    pos[:, :2] = torch.tensor([[-2.0, 0.4], [1.0, 0.2], [1.0, 0.2]])
    yaw[:] = torch.tensor([-math.pi / 2, math.pi / 2, math.pi / 2])
    candidates[:, :, 0, 0] = 0.3
    actual = labels(levels, pos, yaw, feet, candidates)
    assert (actual[:2, :, 0, 0] == 1).all() and (actual[:2, :, 0, 1] < 0).all()
    assert (actual[2, :, 0, 0] == 0).all() and (actual[:, :, 1:, 0] == 0).all()


def test_swing_uses_present_height_and_preserves_common_reference():
    boxes = scene([[0, 0, 0.035, 0.04, 0.067]], [[0, 0, 0.035, 0.04, 0.025]])
    levels, pos, yaw, feet, candidates = query(2)
    feet[:, :, 0] = -0.3
    candidates[:, :, :, 0] = 0.3
    candidates[:, :, 1, 0] = -0.057  # partial front landing risk, no obstacle along the approach
    swing = PlacementLabels(boxes, "cpu", "swing")
    out = swing(levels, pos, yaw, feet, candidates)
    assert (out[:, :, 0, 0] == 0).all()
    assert (out[0, :, 0, 2] == 1).all() and (out[1, :, 0, 2] == 0).all()
    assert (out[..., 2] >= out[..., 0]).all()
    for method in ("probability", "clearance", "direct"):
        common = PlacementLabels(boxes, "cpu", method)(levels, pos, yaw, feet, candidates)
        torch.testing.assert_close(out[..., :2], common, atol=0, rtol=0)
    feet[:, :, 2] += 0.12
    raised = swing(levels, pos, yaw, feet, candidates)
    torch.testing.assert_close(raised[..., :2], out[..., :2])
    assert (raised[:, :, 0, 2] == 0).all()
    torch.testing.assert_close(raised[:, :2, 1, 2], raised[:, :2, 1, 0])
