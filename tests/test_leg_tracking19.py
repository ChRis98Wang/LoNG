"""V19 per-leg command matching in a fixed lane frame, independent of trace sampling."""

import pytest
import torch

from long_t1.isaac.placement_trace import PlacementTrace
from long_t1.isaac.placement_tracking import PlacementTracker


class Pairing:
    def __init__(self, budget=1, frozen=True):
        self.trace = PlacementTrace(budget, "cpu", score_policy=True)
        self.trace.freeze_world = frozen
        self.trace.record_outcomes = True
        self.tracker = PlacementTracker(2, "cpu", precision=True)
        self.ticks = torch.zeros(2, dtype=torch.long)
        # +90 degrees yaw. A local +30mm longitudinal command maps to +Y.
        h = 2**-0.5
        self.root = torch.tensor([[2.0, 4.0, 0.40, 0.0, 0.0, h, h]]).repeat(2, 1)
        self.origin = torch.tensor([[1.0, 3.0, 0.0]]).repeat(2, 1)
        self.feet = torch.zeros(2, 4, 3)
        self.feet[:, :, :2] = torch.tensor([1.0, 1.03])

    def tick(self, force, *, active=True, hit=False):
        tr = self.trace
        decision = torch.zeros(2, 4, 6)
        if active:
            decision[:, 0] = torch.tensor([1, 17, 1, 0.75, 0.03, 0.0])
        tr.propose_lock({}, decision, torch.zeros(2, 4, 2))
        tr.command(self.root, self.origin, torch.zeros(2, 12))
        self.ticks += 1
        loads = torch.full((2, 4), 8.0)
        loads[:, 0] = torch.as_tensor(force)
        toy = torch.zeros_like(loads)
        if hit:
            toy[0, 0] = 30
        return self.tracker.update(
            self.feet,
            loads,
            torch.ones(2, 4, 2),  # distinct centre reference
            torch.ones(2, 4, dtype=torch.bool),
            toy,
            torch.ones(2, dtype=torch.bool),
            trace=tr,
            ticks=self.ticks,
            choice=tr.choice,
        )

    def samples(self):
        rows = [{"env": 0}]
        self.trace.attach(rows)
        return rows[0]["placement_trace"]


@pytest.mark.parametrize("budget", [0, 1])
@pytest.mark.parametrize("frozen", [False, True])
def test_fixed_at_acquisition_preserves_odometry_error_and_legacy_behavior(
    budget, frozen
):
    s = Pairing(budget, frozen)
    s.tick(8)
    s.tick(8)
    # The physical base advanced 25 mm more than the estimated pose
    # before release. The real foot still hits the original command.
    s.root[:, 0] += 0.025
    for f in (0, 0, 8, 8):
        reward = s.tick(f)
    count, error, hit = s.tracker.selected[0].tolist()
    assert count == 1 and hit == int(frozen)
    assert error == pytest.approx(0.0 if frozen else 0.025, abs=1e-6)
    assert bool(reward[0] == 0) == frozen
    assert s.tracker.totals()[0, 2] == 0  # no centre hit
    assert not s.tracker.rear.any()
    if budget:
        (row,) = s.samples()
        assert row["prediction_tick"] == 0
        assert row["candidate_error_m"] == pytest.approx(error, abs=1e-6)
        assert row["candidate_shift_m"] == pytest.approx(
            0.025 if frozen else 0.0, abs=1e-6
        )
        assert row["at_lock"]["candidate_xy_m"] == pytest.approx(
            [1.0 if frozen else 1.025, 1.03]
        )


def test_consume_once_per_confirmed_swing_without_penalizing_distance_to_centre():
    s = Pairing()
    for f in (8, 8, 0, 8, 0, 0, 8, 8):  # includes false unload
        s.tick(f)
    assert s.tracker.selected[0, 2] == 1
    # A second physical swing during the same lock cannot claim it again.
    s.feet[0, 0, 0] += 0.08
    for f in (0, 0, 8, 8):
        reward = s.tick(f)
    assert s.tracker.selected[:, 0].tolist() == [1, 1]
    assert s.tracker.lock_counts.tolist() == [[1, 0, 0, 1]] * 2
    # Both missed a lock. Different centre distances have no effect.
    assert reward.tolist() == pytest.approx([-0.02, -0.02])
    assert [r["lock_status"] for r in s.samples()] == ["at_release", "missed"]
    s.tick(8, active=False)
    for f in (0, 0, 8, 8):
        s.tick(f)
    assert s.tracker.selected[:, 0].tolist() == [2, 2]
    assert s.tracker.selected[:, 2].tolist() == [1, 2]


def test_partial_reset_and_whole_leg_contact_store_independent_outcomes():
    s = Pairing(budget=0)
    s.tick(8)
    s.tick(8)
    ids = torch.tensor([0])
    s.trace.reset(ids)
    s.tracker.reset(ids)
    s.ticks[ids] = 0
    s.root[:, 0] += 0.05
    s.feet[0, 0, 0] += 0.05
    s.tick(8)
    s.tick(8)
    s.tick(0)
    s.tick(0, hit=True)
    assert s.trace.leg_events[:, 0, 3].tolist() == [True, False]
    s.tick(8)
    reward = s.tick(8)
    assert s.tracker.selected[:, 2].tolist() == [1, 1]
    assert reward.tolist() == pytest.approx([-0.02, 0.0])


def test_replacement_during_previous_swing_is_not_consumed_at_landing():
    s = Pairing()
    for f in (8, 8, 0, 0):
        s.tick(f)
    s.tick(0, active=False)
    # A new command starts at impact. It did not own that physical swing.
    for f in (8, 8, 0, 0, 8, 8):
        s.tick(f)
    assert [r["prediction_tick"] for r in s.samples()] == [0, 5]
    assert s.tracker.selected[:, 0].tolist() == [2, 2]
