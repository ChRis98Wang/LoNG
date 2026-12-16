"""Exercise the simulator, controller clocks and episode bookkeeping together."""
from contextlib import closing
from pathlib import Path
import tomllib

import mujoco as mj
import numpy as np
import pytest
import torch

from long_t1.env import T1Env, _contacts
from long_t1.task import DT, Curriculum


@pytest.fixture
def cfg():
    path = Path(__file__).resolve().parents[1] / "configs/t1.toml"
    with path.open("rb") as f:
        settings = tomllib.load(f)
    settings["task"].update(scene="flat", hold_s=3 * DT)
    settings["camera"].update(width=16, height=12, delay_steps=1, drop_prob=0.)
    return settings


def test_async_reset_preserves_phase_sensor_and_random_stream(cfg):
    actions = torch.full((2, 12), 0.01)
    with closing(T1Env(cfg, 2, 17, workers=2)) as env, closing(T1Env(cfg, 2, 17)) as control:
        env.reset()
        control.reset()
        # Tick 6 delivers the second ToF frame, captured at tick 5.
        for _ in range(6):
            obs = env.step(actions)[0]
            control.step(actions)
        assert obs["timing"][1, 1] == 1 and obs["grid"][1, 1].any()
        assert obs["phase"][1].any()
        old = {key: x[1].clone() for key, x in obs.items()}
        after = env.reset([True, False])
        assert env.ticks.tolist() == [0, 6]
        assert not after["phase"][0].any() and not after["grid"][0].any()
        assert after["timing"][0, 1] == 0
        for key, expected in old.items():
            assert torch.equal(after[key][1], expected), key
        # Check that the next packet, observation noise and phase remain aligned.
        for step in range(5):
            got, expected = env.step(actions)[0], control.step(actions)[0]
            assert got["timing"][1, 1] == int(step == 4)
            for key in got:
                torch.testing.assert_close(got[key][1], expected[key][1])


def test_rolling_wheels_have_negligible_contact_slip(cfg):
    with closing(T1Env(cfg, 1, 7)) as env:
        env.reset()
        m, d = env.models[0], env.datas[0]
        d.qpos[2] -= .0001  # Small preload for finite normal forces.
        d.qvel[0] = .35
        d.qvel[env.widx] = .35 / .07
        mj.mj_forward(m, d)
        force, slip, hit = _contacts(m, d, env.foot_ids[0])
        assert (force > 5).all() and not hit
        np.testing.assert_allclose(slip[:2], .35, atol=1e-6)
        assert (slip[2:] < .001).all()
        d.qvel[env.widx] = 0
        mj.mj_forward(m, d)
        _, locked, _ = _contacts(m, d, env.foot_ids[0])
        np.testing.assert_allclose(locked[2:], .35, atol=1e-6)


def test_goal_is_local_with_wrapped_heading(cfg):
    with closing(T1Env(cfg, 1, 7)) as env:
        env.reset()
        d = env.datas[0]
        d.qpos[3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        mj.mj_forward(env.models[0], d)
        env.goals[0] = [2., 0., -np.pi]
        goal = env._observe()["clean_goal"][0]
        # Robot faces +Y, so world +X is on its right and yaw error wraps to +pi/2.
        np.testing.assert_allclose(goal, [0, -2 / np.sqrt(4.01), np.log(3.), 0, 1], atol=1e-6)
        assert env.heading[0] == pytest.approx(np.pi / 2)


def test_capture_requires_uninterrupted_hold_for_success(cfg):
    with closing(T1Env(cfg, 1, 7)) as env:
        env.reset()
        zero = torch.zeros(1, 12)
        env.goals[:] = 0
        assert not env.step(zero)[4]
        assert env.captured[0] and env.hold[0] == 1
        env.goals[0, 2] = .8
        assert not env.step(zero)[4]
        assert env.captured[0] and env.hold[0] == 0
        env.goals[0, 2] = 0
        for _ in range(2):
            assert not env.step(zero)[4]
        _, _, terminated, truncated, records = env.step(zero)
        assert not terminated.item() and truncated.item()
        assert records[0]["reason"] == "success" and records[0]["captured"]
        assert records[0]["duration_s"] == pytest.approx(5 * DT)


def test_physical_failure_overrides_timeout_and_capture(cfg):
    with closing(T1Env(cfg, 2, 7)) as env:
        env.reset()
        env.goals[:] = 0
        env.limit[:] = 1
        # Flip one base in free space so tilt alone triggers termination.
        env.datas[1].qpos[2:7] = [.8, 0., 1., 0., 0.]
        obs, rewards, terminated, truncated, records = env.step(torch.zeros(2, 12))
        assert terminated.tolist() == [False, True]
        assert truncated.tolist() == [True, False]
        assert [(r["reason"], r["captured"]) for r in records] == [
            ("timeout", True), ("failure", False)]
        assert (rewards[1] < rewards[0]).all()
        assert (obs["remaining"] == 0).all() and env.ticks.tolist() == [1, 1]


def test_curriculum_ignores_episodes_from_previous_level():
    c = Curriculum(window=4, promote=.75, demote=.25)
    for passed in (True, False, True):
        c.record("flat", passed)
    assert c.level == 0
    c.record("flat", True)
    assert c.level == 1
    c.record("flat", False)
    assert not c.results
    for passed in (True, False, False, False):
        c.record("post", passed)
    assert c.level == 1  # Exactly at the demotion threshold.
    for _ in range(4):
        c.record("post", False)
    assert c.level == 0


@pytest.mark.parametrize("evaluation", [True, False])
def test_only_reset_rows_adopt_training_curriculum(cfg, evaluation):
    cfg["task"].update(scene="curriculum", window=1, hold_s=DT)
    with closing(T1Env(cfg, 2, 3, evaluation=evaluation)) as env:
        env.reset()
        env.goals[0] = 0
        _, _, _, done, records = env.step(torch.zeros(2, 12))
        assert done.tolist() == [True, False] and records[0]["reason"] == "success"
        assert env.names == ["flat", "flat"]
        env.reset(done.numpy())
        assert env.names == ["flat" if evaluation else "post", "flat"]
