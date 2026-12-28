"""V20 CPU checks: staged requests, parking and per-leg touchdown accounting."""

import math

import pytest
import torch

from long_t1.isaac.placement_trace import PlacementTrace
from long_t1.isaac.placement_tracking import PlacementTracker
from long_t1.isaac.precision_control import (
    StepRequests,
    filter_residual,
    parking_control,
    parking_rate,
    placement_zone,
)
from long_t1.isaac.task import goal_features
from long_t1.phase import PhaseClock


def goals(ranges, heading=0.0):
    x = torch.as_tensor(ranges, dtype=torch.float32)
    return goal_features(
        torch.stack((x, x * 0), 1), torch.zeros_like(x) + torch.as_tensor(heading)
    )


def swing(n):
    p = 0.63 * math.tau
    return torch.tensor([math.sin(p), math.cos(p)] * 4).repeat(n, 1)


def test_parking_hysteresis_taper_and_heading_recovery():
    goal = goals(
        [0.08, 0.11, 0.11, 0.14, 0.06, 0.15, 0.25, 0.40, 0.8],
        [0, 0.08, 0.08, 0, 0.11, 0, 0, 0, 0],
    )
    parked = torch.tensor([False, True, False, True, True, False, False, False, False])
    stop, activity = parking_control(goal, parked, 0.14, 0.10)
    assert stop.tolist() == [True, True] + [False] * 7
    assert activity[:2].tolist() == [0, 0]
    assert 0 < activity[4] < activity[5] < activity[6] < activity[7] == activity[8] == 1
    assert placement_zone(goal).tolist() == [False] * 8 + [True]
    # An estimator oscillating around the entry threshold should not restart.
    for distance in (0.101, 0.099, 0.09, 0.12):
        stop, activity = parking_control(goals([distance]), stop[:1], 0.14, 0.10)
        assert stop.item() and not activity.item()


def test_phase_and_actuator_slew_preserve_raw_ppo_sample():
    clock = PhaseClock(2)
    clock.reset(activity=1.0)
    _, target = parking_control(
        goals([0.02, 0.8]), torch.zeros(2, dtype=torch.bool), 0.14, 0.10
    )
    raw = torch.ones(2, 12)
    prev = torch.zeros_like(raw)
    last = 1.0
    for _ in range(10):
        preview = clock.preview(target)
        residual = filter_residual(prev, raw, preview.activity)
        assert torch.all(raw == 1) and torch.all(prev == 0)
        assert residual[1, 0] == 1 and 0 < residual[0, 0] <= last
        last = residual[0, 0]
        actual = clock.step(target)
        torch.testing.assert_close(preview.features, actual.features)
    assert not actual.features[0].any() and last == pytest.approx(0.15)


def test_parking_refinement_does_not_pay_for_repeated_entries_or_waiting():
    d = torch.tensor([0.50, 0.12, 0.03, 0.12, 0.50])
    z = torch.zeros(4)
    delta = parking_rate(d[:-1], d[1:], z, z, 0.14)
    assert delta[0] > 0 and delta.sum().abs() < 1e-6
    assert not parking_rate(z, z, z, z, 0.14).any()
    assert (parking_rate(z, z, z + 0.12, z + 0.15, 0.14) < 0).all()


def test_only_eight_neighbors_when_walking_and_no_redraw_on_reset_or_jitter():
    n = 128
    req = StepRequests(n, "cpu", 123)
    phase = swing(n)
    far = goals([1.0] * n)
    near = goals([0.15] * n)
    assert not req.step(phase * 0, far)[..., 1].any()
    initial = req.step(phase, far)
    assert set(initial[..., 0].unique().tolist()) == {6, 7, 8, 11, 13, 16, 17, 18}
    assert initial[..., 1].all()
    assert not req.step(phase, near)[..., 1].any()
    assert req.step(phase, far).equal(initial)
    rng = req.rng.get_state()
    req.reset(torch.tensor([0]))
    assert rng.equal(req.rng.get_state()) and not req.armed[0].any()
    assert req.step(phase, far)[1:].equal(initial[1:])
    req.step(phase * 0, far)
    assert not req.step(phase, far).equal(initial)


def test_no_idle_penalty_keep_crossing_lock_and_count_missed_steps():
    # Parallel lanes: no commands, walking without a lock, and two back feet
    # pre-armed before the braking boundary (one accepted and one refused).
    n = 3
    trace = PlacementTrace(n, "cpu", score_policy=True)
    trace.freeze_world = True
    tracker = PlacementTracker(n, "cpu", precision=True)
    root = torch.zeros(n, 7)
    root[:, -1] = 1
    feet = torch.zeros(n, 4, 3)
    choice = torch.zeros(n, 4, 6)
    choice[2, 2, :4] = torch.tensor([1.0, 8.0, 1.0, 0.5])
    choice[2, 3, :4] = torch.tensor([1.0, 6.0, 0.0, 0.5])
    for tick, load in enumerate([8, 8, 0, 0, 8, 8], 1):
        trace.propose_lock({}, choice, feet[..., :2])
        trace.command(root, root[:, :3], torch.zeros(n, 12))
        zone = torch.tensor([False, tick <= 3, tick < 3])[:, None].expand(n, 4)
        reward = tracker.update(
            feet,
            torch.full((n, 4), float(load)),
            feet[..., :2] + 0.4,
            torch.ones(n, 4, dtype=torch.bool),
            torch.zeros(n, 4),
            zone,
            trace=trace,
            ticks=torch.full((n,), tick),
            choice=trace.choice,
        )
    assert tracker.totals()[:, 5].tolist() == [0, 4, 2]
    assert tracker.lock_counts.tolist() == [[0] * 4, [0, 0, 0, 4], [1, 0, 1, 0]]
    assert tracker.rear[:, :2].tolist() == [[0, 0], [2, 0], [2, 1]]
    assert tracker.selected[:, 2].tolist() == [0, 0, 1]
    assert reward.tolist() == pytest.approx([0.0, -0.08, -0.02])
    rows = [{"env": i} for i in range(n)]
    trace.attach(rows)
    assert {t["lock_status"] for t in rows[0]["placement_trace"]} == {"uncommanded"}
    assert sum(t["moving"] for t in rows[2]["placement_trace"]) == 2
    # A consumed lock persisting in early support cannot turn an idle shuffle
    # into a second command or a missed step.
    for tick, load in enumerate([0, 0, 8, 8], 7):
        trace.propose_lock({}, choice, feet[..., :2])
        trace.command(root, root[:, :3], torch.zeros(n, 12))
        reward = tracker.update(
            feet,
            torch.full((n, 4), float(load)),
            feet[..., :2] + 0.4,
            torch.ones(n, 4, dtype=torch.bool),
            torch.zeros(n, 4),
            zone,
            trace=trace,
            ticks=torch.full((n,), tick),
            choice=trace.choice,
        )
    assert not reward.any()
    assert tracker.totals()[:, 5].tolist() == [0, 4, 2]


def test_park_and_place_lock_boundaries_match_ppo_replay():
    from long_t1.lock import LockedPlacementHead

    head = LockedPlacementHead(
        32, "clearance", (0.20, 0.28, 0.32), False, whole_leg=True
    )
    head.precision_stage = "place"
    goal = goals([0.42, 0.42, 0.39, 0.39])
    phase = swing(4)
    stream = StepRequests(2, "cpu", 42)
    req = torch.cat([stream.step(phase[i : i + 2], goal[i : i + 2]) for i in (0, 2)])
    proprio = torch.zeros(4, 47)
    proprio[:, 8] = -1
    obs = {
        "proprio": proprio,
        "goal": goal,
        "phase": phase,
        "step_request": req,
        "odom_pose": torch.zeros(4, 3),
    }
    state = torch.zeros(3, 2, 32)
    done = torch.tensor([[False, True], [False, False]])
    args = (torch.zeros(2, 2, 32), obs, state, done, torch.zeros(2, 2, 12))
    _, delta, _, route, _, _ = head.execute(*args)
    assert torch.equal(route[:2, :, 1], req[:2, :, 0])
    assert route[0].equal(route[2])  # keep the foot's command across braking
    assert not route[3].any()  # the reset lane cannot start another
    assert delta[:1].abs().sum() > 0
    obs.pop("step_request")
    assert not head.execute(*args)[3].any()  # missing orders cannot select autonomously
    replay = head.execute(*args, replay=route)
    torch.testing.assert_close(replay[1], delta)
    obs["step_request"] = req
    head.precision_stage = "park"
    _, delta, _, route, _, _ = head.execute(*args)
    assert not route.any() and not delta.any()


def test_clock_cost_uses_actual_impact_and_fades_when_parked():
    from types import SimpleNamespace

    from long_t1.isaac.placement_tracking import LockedChoice

    n = 5
    tracker = PlacementTracker(n, "cpu", precision=True)
    feet = torch.zeros(n, 4, 3)
    valid = torch.ones(n, 4, dtype=torch.bool)
    choice = LockedChoice(feet[..., :2], valid, valid)
    trace = SimpleNamespace(freeze_world=True, observe=lambda *a, **kw: None)
    time = torch.tensor([0, 0.25, 0.99, 0.25, 0.25])[:, None].expand(-1, 4)
    activity = torch.tensor([1, 1, 1, 0, 1.0])
    for t, load in enumerate([9, 9, 0, 0, 9, 9]):
        phase = SimpleNamespace(
            phase=time if t == 4 else torch.zeros_like(time), activity=activity
        )
        toys = torch.zeros_like(time)
        if t == 4:
            toys[-1] = 1
        cost = tracker.update(
            feet,
            torch.full_like(time, load),
            feet[..., :2],
            valid,
            toys,
            valid,
            trace=trace,
            choice=choice,
            touchdown_phase=phase,
        )
    assert cost[0] == cost[3] == 0
    assert -0.012 <= cost[1] < cost[2] < 0
    assert cost[4] < cost[1]
    assert tracker.clock_stats[:, 0].tolist() == [4, 4, 4, 4, 0]
    tracker.reset(torch.tensor([1]))
    assert not tracker.clock_stats[1].any() and tracker.clock_stats[2].any()
