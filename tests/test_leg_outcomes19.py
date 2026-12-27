"""The loss sees only executed locks on the correct leg, time and episode."""

import pytest
import torch

from long_t1.isaac.leg_outcomes import label_outcomes
from long_t1.isaac.placement_tracking import PlacementTracker

UNLOAD, IMPACT, LANDED, HIT = range(4)


def rollout(n=1, t=10):
    routes = torch.zeros(t, n, 4, 5)
    active = torch.zeros(n, 4, dtype=torch.bool)
    events = torch.zeros(t, n, 4, 4, dtype=torch.bool)
    done = torch.zeros(t, n, dtype=torch.bool)
    return routes, active, events, done


def choose(routes, start, end, leg=slice(None), *, confidence=0.75):
    routes[start:end, :, leg] = torch.tensor([1, 12, confidence, 0.3, 0.12])


def flight(events, first=2, impact=6, landing=7):
    events[first, ..., UNLOAD] = True
    events[impact, ..., IMPACT] = True
    events[landing, ..., LANDED] = True


def test_correct_tick_leg_and_candidate_only_once():
    r, a, e, d = rollout(n=2)
    choose(r, 1, 4, 0)  # pre-armed, expires before physical landing
    choose(r, 2, 8, 1)  # acquired on first unload
    choose(r, 4, 9, 2)  # acquired mid-swing
    choose(r, 6, 9, 3)  # late acquisition at physical impact
    flight(e)
    e[1, 0, 0, HIT] = True
    e[7, 1, 0, HIT] = True  # include the second sample confirming landing
    e[6, 0, 1, HIT] = True
    e[8, 1, 1, HIT] = True  # after landing
    e[2, 1, 2, HIT] = True  # before delayed acquisition
    e[5, 0, 2:, HIT] = True
    e[7, 1, 3, HIT] = True
    labels = label_outcomes(r.requires_grad_(), a, e, d)
    expected = torch.full((10, 2, 4), -1.0)
    expected[1, :, 0] = 1
    expected[2, :, 1] = torch.tensor([1, 0])
    expected[4, :, 2] = torch.tensor([1, 0])
    torch.testing.assert_close(labels, expected)
    assert not labels.requires_grad
    assert int((labels >= 0).sum()) == 6 and int((labels == 1).sum()) == 4


def test_terminal_hit_and_autoreset_dont_leak_between_episodes():
    r, a, e, d = rollout(n=2)
    choose(r, 0, 9)  # no inactive frame between episodes
    d[2, 0] = True
    e[1, 0, :2, UNLOAD] = True
    e[2, 0, [0, 2], HIT] = True  # leg 2 hit before first lift
    flight(e, first=4)
    e[5, 0, 1, HIT] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[0, 0] = torch.tensor([1, -1, 1, -1])
    expected[3, 0] = torch.tensor([0, 1, 0, 0])
    expected[0, 1] = 0
    torch.testing.assert_close(labels, expected)


def test_one_attempt_per_swing_even_on_refusal_or_previous_rollout_lock():
    r, a, e, d = rollout()
    a[0, 0] = True
    choose(r, 0, 3)
    r[:3, :, 1, 2] = 0  # refusal
    r[:3, :, 2, 1] = -1  # no candidate
    choose(r, 4, 8)
    flight(e)
    e[5, ..., HIT] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[0, 0, 3] = 1
    torch.testing.assert_close(labels, expected)


def test_expired_prearm_does_not_claim_next_release_or_its_collision():
    r, a, e, d = rollout()
    choose(r, 0, 2)
    e[1, ..., UNLOAD] = True  # one-tick false release
    choose(r, 3, 9, 0)
    flight(e, first=4)
    e[5, ..., HIT] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[3, 0, 0] = 1
    torch.testing.assert_close(labels, expected)


def test_no_assumed_negatives_on_rollout_tail_unknown_release_or_no_liftoff():
    r, a, e, d = rollout()
    choose(r, 1, 10)
    e[3, 0, :2, UNLOAD] = True
    e[9, 0, :2, IMPACT] = True  # no following confirmation in this rollout
    e[9, 0, 1, HIT] = True
    e[4, 0, 2, IMPACT] = True  # release not in rollout
    e[5, 0, 2, LANDED] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[1, 0, 1] = 1
    torch.testing.assert_close(labels, expected)


def test_held_route_cannot_claim_two_swing_cycles():
    r, a, e, d = rollout()
    choose(r, 0, 10)
    flight(e, first=1, impact=3, landing=4)
    flight(e, first=5, impact=7, landing=8)
    e[6, ..., HIT] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[0] = 0
    torch.testing.assert_close(labels, expected)


def test_real_tracker_bounce_keeps_first_decision_until_confirmation():
    r, a, e, d = rollout()
    choose(r, 1, 4)
    tracker = PlacementTracker(1, "cpu")

    class Trace:
        def observe(self, ticks, first, impact, landed, *_):
            e[ticks, ..., :3] = torch.stack((first, impact, landed), -1)

    trace = Trace()
    for tick, load in enumerate([7, 3, 0, 0, 8, 0, 0, 10, 4, 5]):
        tracker.update(
            torch.zeros(1, 4, 3),
            torch.full((1, 4), load),
            torch.zeros(1, 4, 2),
            torch.ones(1, 4, dtype=torch.bool),
            torch.zeros(1, 4),
            torch.ones(1, dtype=torch.bool),
            trace=trace,
            ticks=tick,
        )
    assert e[:, 0, 0, IMPACT].nonzero().flatten().tolist() == [4, 7]
    assert e[:, 0, 0, LANDED].nonzero().flatten().tolist() == [8]
    e[4, 0, 0, HIT] = e[5, 0, 1, HIT] = e[8, 0, 2, HIT] = True
    labels = label_outcomes(r, a, e, d)
    expected = torch.full_like(labels, -1)
    expected[1, 0] = torch.tensor([1, 1, 1, 0])
    torch.testing.assert_close(labels, expected)


def test_invalid_shapes_fail_before_broadcast():
    r, a, e, d = rollout()
    with pytest.raises(ValueError):
        label_outcomes(r, a, e, d[:, :, None])
    with pytest.raises(ValueError):
        label_outcomes(r.flatten(2), a, e, d)
