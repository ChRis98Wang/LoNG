"""Sensor-side controller locks paired with post-physics events, without Isaac Lab."""

import json

import pytest
import torch

from long_t1.isaac.placement_trace import PlacementTrace
from long_t1.isaac.placement_tracking import LOCK_KEYS, PlacementTracker


class Scene:
    def __init__(self, budget=1, n=2):
        self.trace = PlacementTrace(budget, "cpu", score_policy=True)
        self.tracker = PlacementTracker(n, "cpu")
        self.decision = torch.zeros(n, 4, 6)
        self.feet = torch.zeros(n, 4, 3)
        self.ticks = torch.zeros(n, dtype=torch.long)
        self.moving = torch.ones(n, dtype=torch.bool)
        self.nominal = torch.zeros(n, 4, 2)
        h = 2 ** -0.5
        self.root = torch.tensor([[2., 4., 0., 0., 0., h, h]]).repeat(n, 1)
        self.origin = torch.tensor([[1., 3., 0.]]).repeat(n, 1)
        self.q = torch.zeros(n, 12)
        # 0.2 m ahead and 0.03 m left at yaw +90°, translated by (+1,+1).
        self.feet[..., :2] = torch.tensor([0.97, 1.20])

    def set_attempt(self, leg, *, confidence=0.85, x=0.20):
        self.decision[:, leg] = torch.tensor([1, 13, confidence, 0.75, x, 0.03])

    def tick(self, force):
        self.trace.propose_lock({}, self.decision, self.nominal)
        self.trace.command(self.root, self.origin, self.q)
        self.ticks += 1
        forces = torch.as_tensor(force).expand(*self.feet.shape[:2]).float()
        return self.tracker.update(
            self.feet, forces, self.nominal, torch.ones_like(forces, dtype=torch.bool),
            forces * 0, self.moving, trace=self.trace, ticks=self.ticks, choice=self.trace.choice,
        )

    def rows(self):
        rows = [{"env": i} for i in range(len(self.feet))]
        self.trace.attach(rows)
        json.dumps(rows, allow_nan=False)
        return rows


@pytest.mark.parametrize("budget", [0, 1])
def test_pair_first_attempt_and_measure_the_actual_matched_candidate(budget):
    s = Scene(budget)
    s.tick(8)
    s.set_attempt(0)  # Predicted before the first physical unload.
    s.tick(8)
    s.set_attempt(2, confidence=0)  # Explicit refusal is also binding.
    s.tick(0)
    s.set_attempt(0, x=0.55)  # Later proposals must not replace the first.
    s.set_attempt(2)
    s.tick(0)
    s.set_attempt(1)
    s.tick(4)  # Airborne, 2–5 N is not impact.
    s.set_attempt(3)
    s.set_attempt(1, x=0.55)
    s.tick(8)  # Too late to latch foot 3.
    s.feet.fill_(10)
    reward = s.tick(8)
    assert (reward < 0).all()  # Two unselected steps retain geometric costs.
    assert s.tracker.lock_counts.tolist() == [[1, 1, 1, 1]] * 2
    assert s.tracker.selected[:, 0].tolist() == [2, 2]
    assert s.tracker.selected[:, 2].tolist() == [2, 2]
    assert s.tracker.selected[:, 1].max().item() < 1e-6
    rows = s.rows()
    if not budget:
        assert all("placement_trace" not in row for row in rows)
        return
    fl, fr, rl, rr = rows[0]["placement_trace"]
    assert ["lock_" + row["lock_status"] for row in (fl, fr, rl, rr)] == list(LOCK_KEYS)
    assert fl["prediction_tick"] == 1 and fl["lock_tick"] == 2 and fl["release_tick"] == 3
    assert fr["deferred"] and fr["lock_tick"] == fr["prediction_tick"] == 4
    assert fr["lock_s"] == pytest.approx(0.08)
    assert fr["at_release"]["candidate_xy_m"] is None
    assert fr["at_lock"]["candidate_xy_m"] == pytest.approx([0.97, 1.20])
    assert fr["at_lock"]["phase_weight"] == pytest.approx(0.75)
    assert fr["candidate_shift_m"] == pytest.approx(0.35)
    assert fr["candidate_error_m"] < 1e-6
    assert rl["at_lock"]["candidate_xy_m"] is None and "candidate_error_m" not in rl
    assert rr["at_lock"] is rr["prediction_tick"] is rr["lock_tick"] is None
    assert "candidate_error_m" not in rr


def test_false_release_partial_reset_and_bounce_close_the_matching_window():
    s = Scene(budget=2)
    s.tick(8)
    s.tick(8)
    s.set_attempt(0, x=0.55)
    s.tick([0, 8, 8, 8])  # Not confirmed. The next release must start afresh.
    s.decision.zero_()
    s.tick(8)
    s.tick([0, 0, 8, 8])
    s.set_attempt(0)
    s.tick([0, 0, 8, 8])
    s.tick(8)
    ids = torch.tensor([1])
    s.trace.reset(ids)
    s.tracker.reset(ids)
    s.ticks[ids] = 0
    s.set_attempt(1)
    s.tick([8, 0, 8, 8])  # Bounce after impact must not reopen selection.
    s.tick([8, 0, 8, 8])
    s.tick(8)
    s.tick(8)
    assert s.tracker.lock_counts.tolist() == [[0, 1, 0, 1], [0, 0, 0, 0]]
    first, second = s.rows()
    fl, fr = first["placement_trace"]
    assert fl["release_tick"] == 5 and fl["lock_tick"] == 5
    assert fl["candidate_error_m"] < 1e-6 and fr["lock_status"] == "missed"
    assert not second["placement_trace"]
    s.tick([0, 8, 8, 8])
    s.tick([0, 8, 8, 8])
    s.tick(8)
    s.tick(8)
    assert s.rows()[1]["placement_trace"][0]["prediction_tick"] == 0


def test_only_moving_touchdowns_contribute_to_the_partition():
    s = Scene(budget=0)
    s.tick(8)
    s.tick(8)
    s.moving[1] = False
    s.tick(0)
    s.moving.fill_(True)
    s.set_attempt(3, confidence=0)
    s.tick(0)
    s.tick(9)
    s.tick(9)
    assert s.tracker.lock_counts.tolist() == [[0, 0, 1, 3], [0, 0, 0, 0]]


@torch.no_grad()
@pytest.mark.parametrize("control", ["locked", "spatial"])
def test_actor_trace_uses_transported_target_even_when_raw_scores_reverse(control):
    from long_t1.model import LoNG

    robot = LoNG(hidden=32, placement_method="probability", foothold_control=control).eval()
    trace = PlacementTrace(0, "cpu", score_policy=True)
    state = robot.initial_actor_state(1)
    obs = {
        "grid": torch.zeros(1, 2, 40, 30),
        "proprio": torch.zeros(1, 47),
        "goal": torch.zeros(1, 5),
        "phase": torch.tensor([[-1., 0.] * 4]),
        "timing": torch.zeros(1, 2),
        "odom_pose": torch.zeros(1, 3),
    }
    obs["proprio"][0, 8] = -1.
    if control == "spatial":
        obs["foothold_map"] = torch.ones(1, 4, 25, 2)
    root = torch.tensor([[0., 0., 0.4, 0., 0., 0., 1.]])
    origin = torch.zeros(1, 3)
    robot.placement.predict.weight.zero_()
    bias = robot.placement.predict.bias.reshape(4, 25)
    scores = []
    for index, dx in ((18, 0.), (6, 0.03)):
        bias.fill_(9.)
        bias[:, index] = -9.
        obs["odom_pose"][0, 0] = root[0, 0] = dx
        action, state = robot.act(obs, state, placement_trace=trace)
        trace.command(root, origin, action)
        assert trace.choice.accepted.all()
        scores.append(trace.choice.point)
    expected = robot.placement.grid(obs["proprio"], obs["goal"])[:, :, 18]
    torch.testing.assert_close(scores[0], expected)
    torch.testing.assert_close(scores[1], expected)


def test_rear_coverage_preserves_unselected_and_collision_denominators():
    from long_t1.isaac.placement_summary import aggregate
    from long_t1.isaac.placement_tracking import REAR_KEYS, TRACK_KEYS

    s = Scene(budget=0)
    s.tick(8)
    s.tick(8)
    s.set_attempt(2)
    s.tick(0)
    s.tick(0)
    s.tick(7)
    s.tick(7)
    rows = [dict(zip(TRACK_KEYS, t.tolist()), **dict(zip(REAR_KEYS, r.tolist())))
            for t, r in zip(s.tracker.totals(), s.tracker.rear)]
    measured = aggregate(rows)
    assert measured["rear_selected_coverage"] == measured["rear_clean_per_moving"] == .5
    assert measured["rear_selected_hit_rate_2cm"] == 1
    s.tracker.reset(torch.tensor([0]))
    assert not s.tracker.rear[0].any() and s.tracker.rear[1, 0] == 2
