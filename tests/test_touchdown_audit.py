"""Sensor traces for the per-leg stone scorer. No simulation or hardware needed."""

import pytest
import torch

from long_t1.isaac.precision import (
    FIRST,
    PITCH,
    STAGES,
    Touchdown,
    aggregate,
    courses,
    episode,
)


class Trace:
    def __init__(self, levels=(5,), seed=2026):
        self.levels = torch.tensor(levels)
        self.boxes = courses("stones", seed)[1][self.levels]
        self.tracker = Touchdown(len(levels), "cpu")
        self.phase = torch.zeros(len(levels), 4)
        self.x = torch.zeros(len(levels))

    def foot(self, row):
        pads = self.boxes[:, 2 * row + self.tracker.side]
        return torch.cat((pads[..., :2], (pads[..., 4] + self.tracker.radii)[..., None]), -1)

    def push(self, feet, load, top_load=None):
        force = torch.full_like(self.phase, load)
        top = force if top_load is None else torch.full_like(force, top_load)
        self.tracker.update(self.levels, self.boxes, feet, force, self.phase, self.x, top)

    def land(self, feet):
        for force in (0, 0, 30):
            self.push(feet, force)


@pytest.mark.parametrize("ramp", [(0, 0, 10), (0, 0, 2, 3, 5, 10), (0, 0, 3, 10), (0, 0, 5, 10)])
def test_armed_contact_survives_threshold_band(ramp):
    sequence = Trace()
    pads = sequence.foot(0)
    for value in ramp:
        sequence.push(pads, value)
    assert sequence.tracker.hits.tolist() == [[1] * 4]
    # Loading a new pad without a swing cannot trigger a second landing.
    for value in (5, 3, 0, 3, 0, 20):
        sequence.push(sequence.foot(1), value)
    assert sequence.tracker.hits.tolist() == [[1] * 4]


def test_skipped_first_row_does_not_shift_remaining_labels():
    sequence = Trace()
    t = sequence.tracker
    for row in range(1, 8):
        feet = sequence.foot(row)
        sequence.land(feet)
        torch.testing.assert_close(t.hits, torch.full_like(t.hits, row))
        torch.testing.assert_close(t.next_row, torch.full_like(t.hits, row + 1))
        if row < 7:
            label = t.supervision(sequence.boxes, feet, sequence.x)
            torch.testing.assert_close(label[..., :2], sequence.foot(row + 1)[..., :2] - feet[..., :2])
            assert label[..., 2].all()
        else:
            assert not t.supervision(sequence.boxes, feet, sequence.x)[..., 2].any()
        sequence.land(feet)
        assert not t.reward.any()
    record = {}
    episode(record, 5, [v.item() for v in t.summary(torch.tensor([0]))])
    report = aggregate([record])
    assert report["stone_coverage"] == 0.875
    assert report["landing_count"] == 28
    assert report["landing_error_mm"] == 0
    assert report["skipped_rows"] == 4
    assert report["planned_error_mm"] > 0
    assert not t.passed(sequence.levels).item()


def test_arbitrary_multirow_skip_and_per_leg_reset():
    seq = Trace((5, 5))
    feet = seq.foot(0)
    feet[0, 0] = seq.foot(3)[0, 0]
    seq.land(feet)
    t = seq.tracker
    assert t.next_row.tolist() == [[4, 1, 1, 1], [1, 1, 1, 1]]
    assert t.hits.tolist() == [[1] * 4, [1] * 4]
    assert (t.reward[1] - t.reward[0]).item() == pytest.approx(0.36)
    t.reset(torch.tensor([0]))
    assert t.next_row.tolist() == [[0] * 4, [1] * 4]
    assert not t.planned_error[0].any()
    assert not t.air[0].any()


def test_rolling_and_returning_to_closed_rows_never_double_count():
    seq = Trace()
    seq.land(seq.foot(0))
    for row in range(1, 8):
        seq.push(seq.foot(row), 30)
    seq.land(seq.foot(1))
    assert seq.tracker.next_row.tolist() == [[7] * 4]
    assert seq.tracker.hits.tolist() == [[1] * 4]
    assert seq.tracker.attempts.tolist() == [[1] * 4]


def test_128_layouts_have_bounded_strides_and_reject_a_fixed_rail():
    N = 128
    generated = torch.stack([courses("stones", s)[1] for s in range(N)])
    tracker = Touchdown(N, "cpu")
    for level, (n, side, dy, height, _) in enumerate(STAGES):
        active = generated[:, level, : 2 * n].reshape(N, n, 2, 5)
        assert (active[..., 4] > 0).all()
        x, y = active[..., 0], active[..., 1]
        torch.testing.assert_close(x[:, :, 0], x[:, :, 1])
        stride = x.diff(dim=1)
        assert stride.min() >= 0.19 - 1.0e-6 and stride.max() <= 0.25 + 1.0e-6
        assert stride.min() > side
        assert (y[:, :, 0] - y[:, :, 1]).min() > side
        assert (y - torch.tensor([0.15, -0.15])).abs().max() <= dy + 1.0e-6
        levels = torch.full((N,), level)
        torch.testing.assert_close(tracker.goals(levels)[:, 0], x[:, -1, 0] + 0.65)
        if level >= 4:
            assert x[:, 0, 0].std() > 0.01
            assert y.diff(dim=1).abs().max() <= 0.044 + 1.0e-6
            assert (y[:, :, 0] - y[:, :, 1] - 0.30).abs().max() <= 0.006 + 1.0e-6
            for fixed in (True, False):
                seq = Trace([level] * N)
                seq.boxes = generated[:, level]
                for row in range(n):
                    f = seq.foot(row)
                    if fixed:
                        f[:, :, 0] = FIRST + PITCH * row
                        f[:, :, 1] = torch.tensor([0.15, -0.15, 0.15, -0.15])
                    seq.land(f)
                passes = seq.tracker.passed(levels)
                if fixed:
                    assert not passes.any()
                else:
                    assert passes.all()
                    assert (seq.tracker.hits == n).all()


def test_high_stage_static_support_centres_are_inside_t1_action_range():
    """Kinematic witness only, no claim of dynamic balance or step feasibility."""
    from pathlib import Path
    from long_t1.isaac.world import specification
    from long_t1.odometry import foot_centres
    from long_t1.run import load_config

    config = load_config(Path(__file__).resolve().parents[1] / "configs/t1_precision.toml")
    scale = torch.tensor(config["robot"]["action_scale"]).repeat(4)
    _, home, limits = specification()
    home = torch.tensor(home, dtype=torch.float64)
    lo, hi = torch.tensor(limits).T
    # Test all two-row-separated support pairs, with a level trunk 40 cm
    # above the pads. Both front feet are ahead of the passive wheels.
    rails = torch.stack([courses("stones", s)[1][4:] for s in range(128)]).reshape(-1, 8, 2, 5)
    pads = torch.cat((rails[:, 2:], rails[:, :-2]), dim=2).reshape(-1, 4, 5)
    xy = pads[:, :, :2] - pads[:, :, :2].mean(1, keepdim=True)
    z = (torch.tensor([0.022, 0.022, 0.07, 0.07]) - 0.4).view(1, 4, 1).expand(len(xy), -1, -1)
    target = torch.cat((xy, z), dim=2).double()
    q = home.expand(len(target), -1).clone()
    # Independent three-DoF legs permit one vectorized finite-difference
    # Jacobian per axis for every touchdown target in the batch.
    basis = 1.0e-5 * torch.eye(3, dtype=torch.float64).repeat(1, 4)
    for _ in range(6):
        actual = foot_centres(q)
        jacobian = torch.stack([(foot_centres(q + e) - actual) / 1.0e-5 for e in basis], dim=-1)
        q += torch.linalg.solve(jacobian, (target - actual)[..., None]).reshape(-1, 12)
    assert (target - foot_centres(q)).norm(dim=-1).max() < 1.0e-5
    assert ((q - home).abs() <= scale).all()
    assert ((q >= lo) & (q <= hi)).all()
