"""Control/reward agreement and the optional single-boundary FMN trial."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_park_reward import GAMMA, batch
from test_precision_course20 import parent_for, settings

from long_t1.isaac import precision_train as cli
from long_t1.isaac.park_course import ParkCourse
from long_t1.isaac.park_fmn import ParkFMN, thresholds
from long_t1.isaac.park_reward import park_rate
from long_t1.isaac.precision_control import BRAKE_CONTROL, parking_control
from long_t1.isaac.task import DT, goal_features
from long_t1.phase import PhaseClock
from long_t1.run import make_model


def test_estimated_tolerance_stop_heading_and_slew():
    x = torch.tensor([0.60, 0.40, 0.27, 0.15, 0.1401, 0.14, 0.10, 0.10, 0.10, 0.10])
    yaw = torch.tensor([0, 0, 0, 0, 0, 0.10, -0.10, 0.101, -0.20, 0])
    goal = goal_features(torch.stack((x, x * 0), 1), yaw)
    old = torch.zeros(len(x), dtype=torch.bool)
    legacy, speed = parking_control(goal, old, 0.14, 0.10)
    assert not legacy.any() and speed.min().item() == pytest.approx(0.35, abs=1e-4)
    stop, activity = parking_control(goal, old, 0.14, 0.10, BRAKE_CONTROL)
    assert stop.tolist() == [False] * 5 + [True, True, False, False, True]
    assert torch.equal(activity == 0, stop)
    assert activity[0] == activity[1] == 1
    assert activity[2] == pytest.approx(0.5**0.5)
    assert 0 < activity[4] < activity[3] < 0.35
    assert 0 < activity[7] < activity[8] <= 0.35
    clock = PhaseClock(len(x))
    clock.reset(activity=1.0)
    for _ in range(50):
        preview = clock.preview(activity)
        phase = clock.step(activity)
        torch.testing.assert_close(phase.features, preview.features)
    torch.testing.assert_close(phase.activity, activity)
    assert (phase.stance[stop] == 1).all() and (phase.swing[stop] == 0).all()
    assert not phase.features[stop].any()
    with pytest.raises(ValueError):
        parking_control(goal, old, 0.14, 0.10, "typo")


def test_park_matches_clock_and_preserves_walk():
    s = batch(
        [0.14, 0.12, 0.12, 0.12, 0.12, 0.15, 0.15, 0.9],
        [0, 0.10, 0, 0, 0.21, 0.04, 0, 0.25],
    )
    s.angular[2, 2] = 0.20
    s.heading[3] = 0.11
    r = park_rate(s, GAMMA, control=BRAKE_CONTROL)
    assert r[0] == 0 and (r[1:5] < 0).all()
    assert r[5] > 0 > r[6]
    assert park_rate(s, GAMMA)[1] > r[1]
    mask = torch.tensor([True, False] * 4)
    mixed = park_rate(s, GAMMA, control=BRAKE_CONTROL, walking=mask)
    torch.testing.assert_close(mixed[mask], park_rate(s, GAMMA, walking=mask)[mask])
    torch.testing.assert_close(mixed[~mask], r[~mask])


@pytest.mark.parametrize("ending", ["success", "break", "failure", "timeout"])
def test_no_discounted_credit_for_broken_holds(ending):
    s = batch([0.12] * 100)
    s.prior_hold = torch.arange(100)
    s.hold = s.prior_hold + 1
    if ending == "success":
        s.settled[-1] = s.success[-1] = True
    elif ending == "break":
        s.hold[-1] = 0
    elif ending == "failure":
        s.failed[-1] = True
    else:
        s.episode_length_buf[-1] = s.limit[-1]
    credit = DT * park_rate(s, GAMMA, control=BRAKE_CONTROL)
    assert credit[0] > DT * park_rate(s, GAMMA)[0]
    assert (credit[:-1] > 0).all()
    total = credit.double() @ (GAMMA ** torch.arange(100, dtype=torch.double))
    expected = 3 * GAMMA**100 + GAMMA**99 if ending == "success" else 0.0
    assert total.item() == pytest.approx(expected, abs=5e-6)


def report(**kwargs):
    m = {"odo_buffer_steps": 0}
    for h in (100, 400):
        m.update(
            {
                f"odo_n_{h}": 4096,
                f"odo_base_xy_{h}_m": 0.05,
                f"odo_gru_xy_{h}_m": 0.012,
                f"odo_gru_yaw_{h}_rad": 0.01,
            }
        )
    return {**m, **kwargs}


@pytest.mark.parametrize(
    "bad",
    [
        {"odo_n_400": 4095},
        {"odo_gru_yaw_100_rad": None},
        {"odo_gru_yaw_400_rad": 0.051},
        {"odo_base_xy_100_m": 0.014},
        {"odo_gru_xy_400_m": float("nan")},
        {"odo_gru_xy_100_m": 0.031},
        {"odo_base_xy_400_m": 0.0},
    ],
)
def test_shadow_validates_complete_reports_only(bad):
    gate = ParkFMN(thresholds())
    gate.observe("walk", report())
    assert not gate.windows
    gate.observe("brake", report())
    gate.observe("brake", {"odo_buffer_steps": 64})
    assert gate.windows == 1 and not gate.pending
    gate.observe("brake", report(**bad))
    assert gate.windows == 0 and not gate.pending


def test_only_activate_at_clean_boundary_and_reset_before_online():
    course = ParkCourse(torch.zeros(3, dtype=torch.long))
    course.phase = "brake"
    course.streak = 1
    course.window["episodes"] = 23
    course.last["settle"] = 0.63
    gate = ParkFMN(thresholds())
    rt = SimpleNamespace(gain=0.0, defer_shadow=True, replaces_step=True)
    supervisor = SimpleNamespace(runtime=rt, start=None, samples=[])
    cfg = {"gru_odom": {"gain": 0.0}}
    env = Mock()
    env.reset.side_effect = lambda: (rt.gain, rt.defer_shadow)
    for _ in range(2):
        gate.observe("brake", report())
    course.phase = "full"
    assert gate.activate(course, supervisor, cfg, env) is None
    course.phase = "brake"
    supervisor.samples.append(1)
    with pytest.raises(RuntimeError):
        gate.activate(course, supervisor, cfg, env)
    supervisor.samples.clear()
    assert gate.activate(course, supervisor, cfg, env) == (1.0, False)
    assert cfg["gru_odom"]["gain"] == 1
    assert not course.streak and not course.window and not course.last
    gate.observe("brake", report())
    assert gate.activate(course, supervisor, cfg, env) is None
    env.reset.assert_called_once()


def test_experiment_opt_in_and_legacy_inheritance(capsys):
    assert "park_fmn" not in settings("park")
    args = ["--root", "runs/unused", "--park-fmn"]
    cfg = cli.settings(cli.parse(args))
    assert cfg["park_fmn"] == thresholds() and cfg["gru_odom"]["gain"] == 0
    cli.main(args + ["--through", "predict", "--gpus", "2,3", "--dry-run"])
    assert capsys.readouterr().out.count("--park-fmn") == 1
    with pytest.raises(SystemExit):
        cli.parse(args + ["--stage", "place"])
    for legacy in (False, True):
        src = parent_for("park")
        if legacy:
            src["config"].pop("park_control")
            src["config"]["park_reward"] = "park-v3"
        else:
            src["config"]["gru_odom"]["gain"] = 1.0
        place = settings("place")
        cli.transfer(place, make_model(place, "cpu"), src)
        assert place.get("park_control") == src["config"].get("park_control")
        assert place["gru_odom"]["gain"] == float(not legacy)
