"""A confirmed impact scores the pre-release policy choice, independently of trace size."""

import pytest
import torch

from long_t1.isaac.placement_trace import PlacementTrace
from long_t1.isaac.placement_tracking import PlacementTracker


def test_zero_trace_budget_still_rotates_and_scores_proposals():
    trace = PlacementTrace(0, "cpu", score_policy=True)
    point = torch.zeros(1, 4, 2)
    point[..., 0] = 0.2
    trace.proposal = (None, torch.tensor([[1., 0., 1., 1.]]), None, None, point)
    h = 2 ** -0.5
    root = torch.tensor([[2., 4., 0., 0., 0., h, h]])
    trace.command(root, torch.tensor([[1., 3., 0.]]), torch.zeros(1, 12))
    xy, valid = trace.choice
    torch.testing.assert_close(xy[0, 0], torch.tensor([1., 1.2]))
    assert valid.tolist() == [[True, False, True, True]]
    assert trace.commanded is None
    trace.command(root, torch.zeros(1, 3), torch.zeros(1, 12))
    assert trace.choice is None


def test_policy_and_reference_stay_separate_and_misses_keep_a_tail():
    tr = PlacementTracker(4, "cpu")
    feet, target = torch.zeros(4, 4, 3), torch.zeros(4, 4, 2)
    valid = torch.ones(4, 4, dtype=torch.bool)
    moving = valid[:, 0]
    for tick, force in enumerate([10., 10., 0., 0., 9., 9.]):
        forces = torch.full((4, 4), 10.)
        forces[:, 0] = force
        point = torch.full_like(target, 1.)
        accept = valid.clone()
        if tick == 2:
            point.zero_()
            point[:, 0, 0] = torch.tensor([0.01, 0.12, 0.22, 0.4])
            accept[-1, 0] = False
        if tick == 5:
            feet[:, 0, 0] = 1.0  # wheel has rolled since first impact
        result = tr.update(feet, forces, target, valid, forces * 0, moving, choice=(point, accept))
        if tick < 5:
            assert not result.any()
    assert tr.selected[:, 0].tolist() == [1, 1, 1, 0]
    assert tr.selected[:, 1].tolist() == pytest.approx([0.01, 0.12, 0.22, 0.0])
    assert tr.selected[:, 2].tolist() == [1, 0, 0, 0]
    assert (tr.totals()[:, 2] == 1).all()  # distinct geometry reference
    assert result[0] == result[3] == 0
    assert -0.05 < result[2] < result[1] < 0
    tr.reset(torch.tensor([1]))
    assert not tr.selected[1].any() and tr.selected[2, 0] == 1
