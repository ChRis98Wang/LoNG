"""Independent FMN odometry, shadow parity and per-lane reset timing."""

import math

import pytest
import torch

from long_t1.isaac.task import DT
from long_t1.odom_runtime import (
    FMN_CLOCK_HZ,
    FMN_SCHEMA,
    SCHEMA,
    OdomRuntime,
    attach_odom,
)
from long_t1.odometry import LegOdometry


class ScriptedStep:
    """Small deterministic model using the same started mask as the mirrored GRU."""

    def initial_state(self, n):
        return torch.zeros(1, n, 513)

    def step(self, sensors, h):
        assert sensors.shape[-1] == 47
        step = sensors[:, 36:42] * h[0, :, -1:]
        new_h = h.clone()
        new_h[..., 0] += 1
        new_h[..., -1] = 1
        return step, new_h


def measure(odom, args, ids=None):
    return odom.measure(
        *args,
        ids=ids,
        clock_phase=torch.tensor([[0.0, 0.5], [0.5, 0.0]]),
        raw_action=args[0][:, 32:44],
    )


def setup_odom(gain):
    camera = {"pitch_deg": 20, "xyz": [0.25, 0.0, 0.01], "nominal_height": 0.4}
    odom = LegOdometry(2, torch.zeros(12), camera)
    if gain is not None:
        odom.corrector = OdomRuntime(ScriptedStep(), 2, gain, schema=FMN_SCHEMA)
    sensors = torch.zeros(2, 44)
    sensors[:, 2] = 2.0  # Nonzero gyro yaw and wheel speed challenge residual addition.
    sensors[:, 5] = -1.0
    sensors[:, 30:32] = 0.5
    sensors[:, -6:-3] = torch.tensor([0.06, -0.01, 0.2])
    args = (sensors, torch.ones(2, 4), torch.zeros(2, 3))
    ids = torch.arange(2)
    odom.reset(ids)
    measure(odom, args, ids=ids)
    return odom, args


def test_fmn_full_step_is_independent_of_analytic_motion_and_reset_is_lane_local():
    odom, args = setup_odom(1)
    rt = odom.corrector
    assert (rt.hidden[..., -1] == 1).all() and not odom.snapshot().any()
    measure(odom, args)
    assert rt.last_analytic[:, 2].abs().min() > 0
    assert rt.last_features.shape == (2, 47)
    assert rt.last_analytic.shape == (2, 3)
    torch.testing.assert_close(odom.snapshot(), args[0][:, -6:-3])
    ids = torch.tensor([1])
    odom.reset(ids)
    measure(odom, args, ids=ids)
    assert rt.hidden[0, 0, 0] == 2 and rt.hidden[0, 1, 0] == 1
    measure(odom, args)
    x = 0.06 + 0.06 * math.cos(0.2) + 0.01 * math.sin(0.2)
    y = -0.01 + 0.06 * math.sin(0.2) - 0.01 * math.cos(0.2)
    torch.testing.assert_close(
        odom.snapshot(), torch.tensor([[x, y, 0.4], [0.06, -0.01, 0.2]])
    )
    assert rt.hidden[0, 0, 0] == 3 and rt.hidden[0, 1, 0] == 2


def test_lane_pose_is_inverse_of_fmn_home_pose_across_yaw_wrap():
    from long_t1.fmn_odom import lt_pose_move, se2_inverse

    odom, args = setup_odom(1)
    home = torch.zeros(2, 3)
    for i in range(20):
        args[0][:, -6] = 0.03 if i % 2 else 0.07
        args[0][1, -4] = -0.2
        home = lt_pose_move(home, args[0][:, -6:])
        measure(odom, args)
    lane = se2_inverse(home)
    pose = odom.snapshot()
    torch.testing.assert_close(pose[:, :2], lane[:, :2])
    torch.testing.assert_close(pose[:, 2].sin(), lane[:, 2].sin())
    torch.testing.assert_close(pose[:, 2].cos(), lane[:, 2].cos())


@pytest.mark.parametrize("defer", [False, True])
def test_shadow_keeps_analytic_pose_and_sensor_only_inputs(defer):
    baseline, args = setup_odom(None)
    shadow, _ = setup_odom(0)
    rt = shadow.corrector
    rt.defer_shadow = defer
    for _ in range(3):
        torch.testing.assert_close(measure(shadow, args), baseline.measure(*args))
        torch.testing.assert_close(rt.last_features[:, 30:42], args[0][:, 32:44])
    assert rt.hidden[0, 0, 0] == (1 if defer else 4)
    with pytest.raises(ValueError, match="FMN"):
        rt.gain = 0.25
    rt.episode_gain = torch.tensor([0.0, 0.25])
    with pytest.raises(ValueError, match="mixed"):
        measure(shadow, args)


def test_fmn_checkpoint_selects_exact_schema_without_consuming_sampler_rng():
    odom, _ = setup_odom(None)
    before = torch.get_rng_state()
    rt = attach_odom(odom, None, create=True, schema=FMN_SCHEMA)
    assert rt.gain == 0 and rt.hidden.shape == (1, 2, 513)
    ck = {
        "config": {"gru_odom": {"schema": FMN_SCHEMA, "gain": 1}},
        "gru_odom": {"model": rt.model.state_dict()},
    }
    loaded = attach_odom(odom, ck)
    assert loaded.schema == FMN_SCHEMA and loaded.gain == 1
    torch.testing.assert_close(loaded.model.state_dict(), rt.model.state_dict())
    torch.testing.assert_close(torch.get_rng_state(), before)
    with pytest.raises(ValueError, match="mismatch"):
        attach_odom(odom, ck, schema=SCHEMA)
    with pytest.raises(ValueError, match="FMN"):
        attach_odom(odom, ck, gain=0.5)


def test_encoder_mean_speed_raw_action_and_ungated_dual_clock():
    odom, args = setup_odom(0)
    sensors, stance, command = args
    phase = torch.tensor([[0.25, 0.75], [0.50, 0.0]])
    action = torch.arange(24).reshape(2, 12).float()
    sensors[:, :3] = torch.tensor([1.0, 2.0, 3.0])
    sensors[:, 6:18] = 0.1
    sensors[:, 18:32] = 20.0  # Ignored instantaneous dq and wheel readings.
    sensors[:, 32:] = action.clamp(-1, 1)

    def read(ids=None):
        odom.measure(
            sensors, stance, command, ids, clock_phase=phase, raw_action=action
        )
        return odom.corrector.last_features

    odom.reset(torch.arange(2))
    read(ids=torch.arange(2))
    for i, (pos, older) in enumerate([(0.11, 0.1), (0.15, 0.1), (0.22, 0.11)], 1):
        sensors[:, 6:18] = pos
        x = read()
        torch.testing.assert_close(x[:, :6], sensors[:, :6])
        torch.testing.assert_close(x[:, 6:18], 3.0 * sensors[:, 6:18])
        torch.testing.assert_close(
            x[:, 18:30], torch.full((2, 12), 0.3 * (pos - older) / (2 * DT))
        )
        torch.testing.assert_close(x[:, 30:42], action.clamp(-10, 10))
        angle = (phase + i * DT * FMN_CLOCK_HZ) * math.tau
        torch.testing.assert_close(
            x[:, 42:46], torch.cat((angle.sin(), angle.cos()), -1)
        )
        assert (x[:, 46] == -1).all()
    # Reset one lane. The other must keep its two-tick history and phase.
    ids = torch.tensor([0])
    odom.reset(ids)
    sensors[0, 6:18] = -0.01
    read(ids)
    x = read()
    torch.testing.assert_close(x[0, 18:30], torch.zeros(12))
    torch.testing.assert_close(
        x[1, 18:30], torch.full((12,), 0.3 * (0.22 - 0.15) / (2 * DT))
    )
    angle = (phase + torch.tensor([[1.0], [4.0]]) * DT * FMN_CLOCK_HZ) * math.tau
    torch.testing.assert_close(x[:, 42:46], torch.cat((angle.sin(), angle.cos()), -1))


def test_raw_clock_is_required_only_for_fmn():
    odom, args = setup_odom(0)
    with pytest.raises(ValueError, match="clock_phase"):
        odom.measure(*args)
    with pytest.raises(ValueError, match="raw_action"):
        odom.measure(*args, clock_phase=torch.zeros(2, 2))
    rt = attach_odom(odom, None, create=True, schema=SCHEMA)
    odom.measure(*args)
    torch.testing.assert_close(rt.last_features[:, :44], args[0])
    odom.measure(*args, clock_phase=torch.tensor([0.0, 0.5]))
    torch.testing.assert_close(rt.last_features[:, :44], args[0])


def test_shadow_replay_supplies_free_running_clock_and_previous_raw_action():
    from test_locked_control import settings

    from long_t1.run import make_model
    from long_t1.shadow import Shadow

    cfg = settings()
    shadow = Shadow(cfg, make_model(cfg, "cpu"), [3.0, 0.0, 0.0])
    runtime = attach_odom(shadow.odom, None, create=True, schema=FMN_SCHEMA)
    shadow.clock.reset(phase=0.25, activity=0.0)
    origin = shadow.clock.observe().phase[:, :2]
    for i in range(3):
        phase = (origin + i * FMN_CLOCK_HZ * DT) * math.tau
        previous = shadow.raw_action.clone()
        shadow.step(
            1.0 + 0.02 * i,
            [0.2, 0.4, -0.2],
            [0.0, 0.0, -1.0],
            shadow.home,
            torch.ones(12),
            torch.tensor([3.0, 4.0]),
            depth_z=torch.ones(190, 288),
            exposure=1.0 + 0.02 * i,
        )
        x = runtime.last_features
        torch.testing.assert_close(x[0, :3], torch.tensor([0.2, 0.4, -0.2]))
        torch.testing.assert_close(x[:, 18:30], torch.zeros(1, 12))
        torch.testing.assert_close(x[:, 30:42], previous)
        torch.testing.assert_close(
            x[:, 42:46], torch.cat((phase.sin(), phase.cos()), -1)
        )
        torch.testing.assert_close(
            shadow.obs["proprio"][0, 33:35], torch.tensor([0.15, 0.2])
        )


def test_manager_reset_and_mujoco_replay_share_first_sensor_frame_and_pose():
    manager, args = setup_odom(1)
    replay, _ = setup_odom(1)
    ids = torch.arange(2)
    replay.reset(ids)
    # MuJoCo starts at t0 with a normal observation. The Manager instead
    # uses a reset-only t0 read, performed by setup_odom above.
    measure(replay, args)
    torch.testing.assert_close(manager.corrector.hidden, replay.corrector.hidden)
    for tick in range(1, 5):
        args[0][:, 6:18] += 0.003 * tick
        measure(manager, args)
        measure(replay, args)
        torch.testing.assert_close(
            manager.corrector.last_features, replay.corrector.last_features
        )
        torch.testing.assert_close(manager.corrector.hidden, replay.corrector.hidden)
        torch.testing.assert_close(manager.snapshot(), replay.snapshot())
