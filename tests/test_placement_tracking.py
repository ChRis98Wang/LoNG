"""Synthetic 50 Hz traces. These tests do not require an Isaac Lab runtime."""

import pytest
import torch

from long_t1.isaac.placement_tracking import TRACK_KEYS, PlacementTracker


class Trace:
    def __init__(self, n=1):
        self.tracker = PlacementTracker(n, "cpu")
        self.feet = torch.zeros(n, 4, 3)
        self.target = torch.zeros(n, 4, 2)
        self.valid = torch.ones(n, 4, dtype=torch.bool)
        self.moving = torch.ones(n, dtype=torch.bool)
        self.force, self.load = torch.zeros(2, n, 4)

    def tick(self, force, load=0):
        self.force[:] = torch.as_tensor(force)
        self.load[:] = torch.as_tensor(load)
        return self.tracker.update(
            self.feet, self.force, self.target, self.valid, self.load, self.moving
        )

    def stand(self):
        self.tick(8)
        self.tick(8)

    def swing(self):
        self.tick(0)
        self.tick(0)

    def totals(self, row=0):
        return dict(zip(TRACK_KEYS, self.tracker.totals()[row].tolist(), strict=True))


def test_spawn_force_noise_and_rolling_cannot_score():
    trace = Trace()
    trace.feet[:, :, 0] = 2
    # Falling, a single load spike, initial contact, isolated dropouts, roll.
    for force in [0, 0, 10, 0, 0, 10, 10, 0, 10, 0, 2, 0, 5, 6, 10, 10]:
        assert trace.tick(force, load=1).item() == 0
    assert not trace.tracker.totals().any()
    trace.swing()
    trace.tick(5)
    assert trace.tick(6).item() == 0
    assert trace.tick(2).item() == pytest.approx(-0.04)
    for force in [4, 8, 9, 10]:
        trace.feet[:, :, 0] += 0.1
        assert trace.tick(force).item() == 0
    assert trace.totals()["placement_touchdowns"] == 4
    assert trace.totals()["placement_error_sum_m"] == pytest.approx(8)
    assert trace.totals()["placement_swing_collisions"] == 0


def test_locks_liftoff_target_and_measures_first_impact_not_confirmation():
    trace = Trace()
    trace.stand()
    trace.target[0] = torch.tensor([[2.6, 0.1], [2.8, -0.1], [2.2, 0.1], [2.4, -0.1]])
    trace.feet[0, :, :2] = trace.target[0]
    trace.feet[0, :, 2] = torch.tensor([0.022, 0.022, 0.070, 0.070])
    trace.tick(0)
    # Mutate the source buffers in place as an environment would.
    trace.target.fill_(10)
    trace.moving.zero_()
    trace.valid.zero_()
    trace.tick(0)
    trace.tick(3)
    trace.feet[0, 1, 1] += 0.02
    trace.feet[0, 2, :2] += torch.tensor([0.036, 0.048])
    trace.feet[0, 3, 0] += 0.20
    assert trace.tick(9).item() == 0
    assert not trace.tracker.totals().any()
    trace.feet.fill_(10)
    assert trace.tick(8).item() == pytest.approx(-0.015, abs=1e-7)
    assert trace.totals() == pytest.approx(
        {
            "placement_tracked": 4,
            "placement_error_sum_m": 0.28,
            "placement_hits_2cm": 2,
            "placement_clean_hits_2cm": 2,
            "placement_touchdowns": 4,
            "placement_moving_touchdowns": 4,
            "placement_swing_collisions": 0,
            "placement_touchdown_collisions": 0,
        }
    )


def test_invalid_and_stationary_liftoffs_never_retarget_mid_swing():
    trace = Trace(2)
    trace.stand()
    trace.valid[0, 1::2] = False
    trace.target[0, 1::2] = torch.nan
    trace.moving[1] = False
    trace.tick(0)
    trace.moving.fill_(True)
    trace.valid.fill_(True)
    trace.target.zero_()
    trace.feet[..., 0] = 1
    trace.tick(0)
    trace.tick(9)
    torch.testing.assert_close(trace.tick(9), torch.tensor([-0.02, 0.0]))
    assert trace.totals(0)["placement_tracked"] == 2
    assert trace.totals(0)["placement_error_sum_m"] == 2
    assert trace.totals(0)["placement_moving_touchdowns"] == 4
    assert trace.totals(1)["placement_touchdowns"] == 4
    assert trace.totals(1)["placement_moving_touchdowns"] == 0
    assert trace.totals(1)["placement_tracked"] == 0
    assert trace.totals(1)["placement_error_sum_m"] == 0


def test_swing_and_impact_collisions_exclude_clean_hits_once_per_foot():
    trace = Trace()
    trace.stand()
    trace.tick(0, [0.6, 0, 0, 0.5])
    trace.tick(0, [0.6, 0, 0, 0.5])
    trace.tick(3, [0, 0.51, 0, 0.5])
    trace.tick(8, [0, 0, 0.51, 0.5])
    assert trace.tick(9, [0, 0.51, 0.6, 0.5]).item() == 0
    totals = trace.totals()
    assert totals["placement_hits_2cm"] == 4
    assert totals["placement_clean_hits_2cm"] == 1
    assert totals["placement_swing_collisions"] == 2
    assert totals["placement_touchdown_collisions"] == 2
    trace.swing()
    trace.stand()
    assert trace.totals()["placement_clean_hits_2cm"] == 5
    assert trace.totals()["placement_touchdowns"] == 8


def test_single_impact_spike_is_a_swing_collision_only():
    trace = Trace()
    trace.stand()
    trace.swing()
    trace.feet.fill_(1)
    trace.tick(9, [0, 0, 1, 0])
    assert trace.tick(0).item() == 0
    assert not trace.tracker.totals().any()
    trace.feet.zero_()
    trace.stand()
    totals = trace.totals()
    assert totals["placement_swing_collisions"] == 1
    assert totals["placement_touchdown_collisions"] == 0
    assert totals["placement_hits_2cm"] == 4
    assert totals["placement_clean_hits_2cm"] == 3


def test_asynchronous_legs_and_partial_reset_during_pending_impact():
    trace = Trace(4)
    trace.stand()
    trace.tick([0, 8, 8, 0])
    trace.tick([0, 8, 8, 0])
    trace.tick([8, 0, 8, 8])
    trace.tick([8, 0, 8, 8])
    assert (
        trace.tracker.totals()[:, TRACK_KEYS.index("placement_touchdowns")] == 2
    ).all()
    trace.feet[:, 1, 0] = 0.4
    trace.tick([8, 8, 8, 8], [0, 1, 0, 0])
    trace.tracker.reset(torch.tensor([1, 3]))
    torch.testing.assert_close(trace.tick(8), torch.tensor([-0.01, 0.0, -0.01, 0.0]))
    assert not trace.tracker.totals()[[1, 3]].any()
    for row in (0, 2):
        totals = trace.totals(row)
        assert totals["placement_touchdowns"] == 3
        assert totals["placement_clean_hits_2cm"] == 2
        assert totals["placement_touchdown_collisions"] == 1
    trace.tracker.reset(torch.tensor([0, 2]))
    assert not trace.tracker.reward.any()
    assert not trace.tracker.totals().any()
