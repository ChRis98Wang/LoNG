"""Geometry-only checks. No learned checkpoints or contact-force assumptions."""

import math

import pytest
import torch

from long_t1.isaac.layout_bank import EpisodeLayouts
from long_t1.isaac.placement_labels import PlacementLabels
from long_t1.isaac.toy_shapes import fixed_parts
from long_t1.isaac.world import LEGS
from long_t1.placement import Lattice
from scripts.check_knee_geometry import CASES


def evaluate(boxes, *, yaw=None, start=None, target=None):
    n = len(boxes)
    legs = PlacementLabels(boxes, "cpu", "clearance", whole_leg=True)
    candidates = torch.zeros(n, 4, 1, 2)
    if target is not None:
        candidates[:] = torch.tensor(target)
    feet = torch.zeros(n, 4, 3)
    feet[:, :, 2] = torch.tensor([0.022, 0.022, 0.07, 0.07])
    if start is not None:
        feet[:, :, :2] = torch.tensor(start)
    angles = torch.zeros(n) if yaw is None else torch.tensor(yaw)
    return legs(torch.arange(n), torch.zeros(n, 3), angles, feet, candidates)[:, :, 0]


@pytest.mark.parametrize("leg,variant,xy", CASES)
def test_v18_missed_contacts(leg, variant, xy):
    """A nominal centre accepted by V17 overlaps the V18 XML knee cylinder."""
    boxes = torch.from_numpy(fixed_parts("toy_l0_4", 2026, variant))[None]
    original = PlacementLabels(boxes, "cpu", "clearance")
    legs = PlacementLabels(boxes, "cpu", "clearance", whole_leg=True)
    pos = torch.tensor([[*xy, 0.4]])
    lattice = Lattice()
    candidates = lattice(torch.zeros(1, 2), torch.zeros(1, 2))
    feet = torch.zeros(1, 4, 3)
    feet[..., :2] = pos[:, None, :2] + lattice.neutral
    feet[..., 2] = torch.tensor([0.022, 0.022, 0.07, 0.07])
    args = (torch.tensor([0]), pos, torch.zeros(1), feet, candidates)
    old, new = original(*args), legs(*args)
    assert old.shape == (1, 4, 25, 2) and new.shape == (1, 4, 25, 3)
    k = LEGS.index(leg)
    assert old[0, k, 12, 0] == 0 and old[0, k, 12, 1] > 0.01
    p, margin, path = new[0, k, 12]
    assert margin < 0 and 0.5 < p <= path <= 1
    assert (new[..., 2] >= new[..., 0]).all()


def test_yaw_mirror_height_and_empty_lane():
    # Same home wheel centre, a 10 mm box below the left/right axle.
    boxes = torch.tensor(
        [
            [[0.0, -0.058, 0.005, 0.005, 0.052]],
            [[0.0, 0.058, 0.005, 0.005, 0.052]],
            [[0.058, 0.0, 0.005, 0.005, 0.052]],
            [[0.0, -0.058, 0.005, 0.005, 0.025]],
            [[0.0, 0.0, 0.0, 0.0, 0.0]],
            [[-0.10, -0.043, 0.005, 0.005, 0.155]],
        ]
    )
    out = evaluate(boxes, yaw=[0, 0, math.pi / 2, 0, 0, 0])
    assert (out[:3, 2:, 0] > 0.5).tolist() == [
        [True, False],
        [False, True],
        [True, False],
    ]
    assert out[3, 2, 0] == 0
    torch.testing.assert_close(out[4], torch.tensor([[0.0, 0.08, 0.0]]).expand(4, 3))
    # Tall test fixture reaches RL_knee_0 even though ordinary toys cannot.
    assert out[5, 2, 1] < 0 and out[5, 3, 1] > 0


def test_sweep_depends_on_measured_start_and_height():
    boxes = torch.tensor(
        [[[0.0, 0.0, 0.012, 0.012, 0.067]], [[0.0, 0.0, 0.012, 0.012, 0.025]]]
    )
    out = evaluate(boxes, start=(-0.17, 0.0), target=(0.17, 0.0))
    assert not out[..., 0].any()
    assert out[0, 0, 2] > 0.5 and out[1, 0, 2] == 0
    assert not evaluate(boxes, start=(0.16, 0.0), target=(0.17, 0.0))[..., 2].any()


def test_layout_shifts_and_lanes_are_independent():
    boxes = torch.tensor(
        [[[0.23, 0.07, 0.023, 0.025, 0.06]], [[0.73, 0.07, 0.023, 0.025, 0.06]]]
    )
    labels = PlacementLabels(boxes, "cpu", "clearance", whole_leg=True)
    layout = EpisodeLayouts(3, "cpu", "toy_l0_4", 0)
    layout.rows[:] = torch.tensor([0, 0, 1])
    layout.shift[1] = torch.tensor([0.046, -0.023, 0])
    base = torch.tensor([[0.23, 0.07, 0.4]]).expand(3, 3)
    feet = base[:, None, :].expand(3, 4, 3).clone()
    feet[..., 2] = torch.tensor([0.022, 0.022, 0.07, 0.07])
    p, f = layout.label_inputs(base + layout.shift, feet + layout.shift[:, None])
    out = labels(layout.rows, p, torch.zeros(3), f, torch.zeros(3, 4, 1, 2))
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=1e-5)
    assert (out[:2, ..., 1] < 0).all() and (out[2, ..., 1] > 0.07).all()


def test_axle_only_interior_contact_respects_measured_start_z():
    # At t=1/8 the rising RL housing is over this toy. The wheel passes
    # outside it. A release 40 mm higher should clear the same geometry.
    boxes = torch.tensor([[[-0.18, -0.058, 0.008, 0.006, 0.066]]])
    labels = PlacementLabels(boxes, "cpu", "clearance", whole_leg=True)
    feet = torch.zeros(2, 4, 3)
    feet[..., 0] = -0.24
    feet[..., 2] = torch.tensor([0.022, 0.022, 0.070, 0.070])
    feet[1, :, 2] += 0.04
    targets = torch.zeros(2, 4, 1, 2)
    targets[..., 0] = 0.24
    out = labels(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 3),
        torch.zeros(2),
        feet,
        targets,
    )
    assert not out[..., 0].any()
    assert out[0, 2, 0, 2] > 0.5 and not out[0, 3, 0, 2]
    assert not out[1, :, :, 2].any()


def test_link_gap_tracks_pose_and_never_generates_collision_events():
    from long_t1.isaac.foothold import ToySignals
    from long_t1.isaac.leg_geometry import LegGeometry

    boxes = torch.tensor([[[0.0, -0.015, 0.02, 0.02, 0.06]]])
    geometry = LegGeometry(boxes.numpy(), "cpu")
    xyz = torch.zeros(2, 6, 3)
    xyz[..., 2] = 0.5
    xyz[0, 4, 2] = 0.315  # rear left axle 70 mm above floor
    rotation = torch.eye(3).expand(2, 6, 3, 3)
    d = geometry.link_clearance(torch.zeros(2, dtype=torch.long), xyz, rotation)
    assert d.shape == (2, 4) and (d < 0.04).sum() == 1 and d[0, 2] < 0.01
    signals = ToySignals(2, "cpu", {"proximity_warn_dist_m": 0.04})
    mask = torch.ones(2, dtype=torch.bool)
    base = torch.zeros(2, 3)
    signals.update(
        mask,
        torch.zeros(2),
        torch.ones(2, 4, 3),
        boxes.expand(2, -1, -1),
        base,
        base + 1,
        ~mask,
        ~mask,
        link_gap=d,
    )
    assert signals.near[0] > 0 and signals.near[1] == 0
    assert not signals.events.any() and not signals.peak.any()
    assert (signals.foot_clearance > 0.04).all()
