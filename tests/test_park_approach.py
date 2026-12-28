"""Counterexamples for the last few steps. No dynamics claims from these tests."""

import pytest
import torch
from test_park_reward import GAMMA, batch
from test_precision_course20 import parent_for, settings

from long_t1.isaac import precision_train as cli
from long_t1.isaac.evaluate import _park_ab_config
from long_t1.isaac.foothold import trot_rate
from long_t1.isaac.park_probe import probe_config
from long_t1.isaac.park_reward import park_rate
from long_t1.isaac.precision_control import (
    APPROACH_CONTROL,
    BRAKE_CONTROL,
    MIN_STEP_ACTIVITY,
    parking_control,
)
from long_t1.isaac.task import DT, goal_features, reward_rates
from long_t1.phase import PhaseClock, PhaseConfig
from long_t1.run import make_model


def request(x, yaw, control):
    x = torch.as_tensor(x, dtype=torch.float32)
    goal = goal_features(torch.stack((x, x * 0), 1), x * 0 + torch.as_tensor(yaw))
    return parking_control(
        goal, torch.zeros_like(x, dtype=torch.bool), 0.14, 0.10, control
    )


def stability_over_cycle(control):
    """Compare planted and scheduled support under the same stability terms."""
    cfg = settings("park")
    robot = cfg["robot"]
    n = 1000
    clock = PhaseClock(n, cfg=PhaseConfig(**cfg["phase"]))
    _, activity = request([0.15] * n, 0.0, control)
    clock.reset(phase=torch.arange(n) / n, activity=activity)
    phase = clock.observe()
    zero = torch.zeros(n)
    no = zero.bool()
    a = torch.zeros(n, 12)

    def score(force, gap):
        rates, _ = reward_rates(
            robot=robot,
            distance=zero + 0.15,
            heading=zero,
            speed=zero,
            tilt=zero,
            angular=torch.zeros(n, 3),
            force=force,
            slip=torch.zeros_like(gap),
            gap=gap,
            phase=phase,
            action=a,
            previous=a,
            older=a,
            gate=no,
            near=no,
            failed=no,
            standing=no,
        )
        bonus = trot_rate(force, phase, robot)
        return (rates[:, 0] + bonus).mean().item(), int((bonus > 0).sum())

    planted, _ = score(torch.full((n, 4), 40.0), torch.zeros(n, 4))
    # Reference contacts follow the unattenuated gait at identical phase.
    clock.reset(phase=phase.phase[:, 0], activity=1.0)
    foot = clock.observe().stance > 0.5
    scheduled, positive = score(40.0 * foot, robot["clearance_m"] * phase.swing)
    return activity[0].item(), planted, scheduled, positive


def test_clock_preserves_diagonal_reward_at_15cm():
    for control in (None, BRAKE_CONTROL):
        activity, planted, scheduled, positive = stability_over_cycle(control)
        assert activity < 0.5 and positive == 0 and planted > scheduled
    activity, planted, scheduled, positive = stability_over_cycle(APPROACH_CONTROL)
    assert activity == pytest.approx(0.60)
    assert positive > 650 and scheduled > planted


def test_not_a_minimum_base_velocity_and_zero_when_aligned():
    stop, rate = request(
        [0.10, 0.14, 0.139, 0.1401, 0.22, 0.39, 0.41],
        [0.11, 0.10, 0, 0, 0, 0, 0],
        APPROACH_CONTROL,
    )
    assert stop.tolist() == [False, True, True, False, False, False, False]
    assert (rate[~stop] >= MIN_STEP_ACTIVITY).all()
    assert (rate[stop] == 0).all()
    assert 0.6 < rate[5] < rate[6] == 1
    clock = PhaseClock(len(rate))
    clock.reset(activity=1)
    for _ in range(6):
        preview = clock.preview(rate)
        signals = clock.step(rate)
        torch.testing.assert_close(signals.features, preview.features)
    assert not signals.features[stop].any()
    assert (signals.stance[stop] == 1).all()
    # At 15 cm, a controlled ~5 cm/s is preferable to rushing the goal.
    s = batch([0.15, 0.15, 0.12, 0.12], [0.05, 0.25, 0, 0.07])
    rewards = park_rate(s, GAMMA, control=APPROACH_CONTROL)
    assert rewards[0] > rewards[1] and rewards[2] == 0 > rewards[3]


def test_recovery_credit_and_no_undiscounted_oscillation_return():
    s = batch([0.34, 0.34, 0.34, 0.34], [0.10, 0, -0.10, 0.10])
    s.park_best = torch.full_like(s.distance, 0.27)
    s.failed[-1] = True
    old = park_rate(s, GAMMA, control=BRAKE_CONTROL)
    recover, wait, retreat, fall = park_rate(s, GAMMA, control=APPROACH_CONTROL)
    assert old[0] <= 0 < recover and recover > wait > retreat and fall <= 0
    d = torch.tensor([0.22, 0.216, 0.212, 0.208, 0.204, 0.208, 0.22, 0.27, 0.22])
    state = batch(d[1:], (d[:-1] - d[1:]) / DT)
    assert park_rate(state, GAMMA, control=APPROACH_CONTROL).sum() < 0
    walk = ~s.failed
    for control in (None, BRAKE_CONTROL):
        torch.testing.assert_close(
            park_rate(s, GAMMA, control=APPROACH_CONTROL, walking=walk)[walk],
            park_rate(s, GAMMA, control=control, walking=walk)[walk],
        )


def test_hold_credit_is_unchanged_including_interruptions():
    s = batch([0.10] * 100)
    s.prior_hold = torch.arange(100)
    s.hold = s.prior_hold + 1
    for ok in (True, False):
        s.hold[-1] = 100 if ok else 0
        s.settled[-1] = s.success[-1] = ok
        r = park_rate(s, GAMMA, control=APPROACH_CONTROL)
        torch.testing.assert_close(r, park_rate(s, GAMMA, control=BRAKE_CONTROL))
        total = (DT * r.double()) @ (GAMMA ** torch.arange(100, dtype=torch.double))
        assert total.item() == pytest.approx(
            3 * GAMMA**100 + GAMMA**99 if ok else 0, abs=1e-5
        )


def test_approach_is_opt_in_and_keeps_controller_through_place(capsys):
    args = ["--root", "unused", "--park-approach", "--park-fmn"]
    cfg = cli.settings(cli.parse(args))
    assert cfg["park_reward"] == "park-v5" and cfg["park_control"] == APPROACH_CONTROL
    assert cfg["gru_odom"]["gain"] == 0.0
    assert probe_config(cfg, "mean", "clean", None, None, None) == ("v5", 0.0)
    cli.main(args + ["--dry-run", "--gpus", "1,3", "--through", "place"])
    assert capsys.readouterr().out.count("--park-approach") == 1
    with pytest.raises(SystemExit):
        cli.parse(args + ["--stage", "place"])
    parent = parent_for("park")
    parent["config"]["park_reward"] = "park-v5"
    place = settings("place")
    with pytest.raises(ValueError):
        cli.transfer(place, make_model(place, "cpu"), parent)
    _park_ab_config(parent, "v5", "toy_empty_full", 0)
    cli.transfer(place, make_model(place, "cpu"), parent)
    assert place["park_control"] == APPROACH_CONTROL
    assert "park_reward" not in place
    assert settings("park")["park_control"] == BRAKE_CONTROL


def test_distance_summary_uses_matching_tick_and_reports_coverage():
    from scripts.audit_toy import offset_summary

    assert offset_summary([{"min_distance_m": 0.02}]) is None
    row = {
        "min_distance_m": 0.125,
        "park_est_min_m": 0.035,
        "park_est_at_closest_m": 0.170,
        "park_odom_along_at_closest_m": -0.035,
        "park_goal_bias_along_m": 0.010,
    }
    text = offset_summary([row, {}, dict(row, park_est_at_closest_m=float("nan"))])
    assert "1/3 局" in text and "+0.0450 m" in text
    assert "-0.0350 m" in text and "+0.0100 m" in text
