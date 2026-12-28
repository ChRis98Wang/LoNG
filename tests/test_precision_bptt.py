"""Check the two recurrent time scales used by the Precision controller."""

import pytest
import torch
from test_actor_head import WIDTH, Impacts, build

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.isaac.mixed import WALK
from long_t1.odom_runtime import OdomRuntime
from long_t1.odom_supervision import OdomSupervisor
from long_t1.train import collect


class EndingLanes(Impacts):
    """The first post-reset observation is index 3 or 5, respectively."""

    autoreset = True

    def step(self, action):
        obs, reward, _, _, _ = super().step(action)
        failure = torch.tensor([self.tick == 3, False])
        timeout = torch.tensor([False, self.tick == 5])
        self.final_obs = obs
        rows = [
            {"env": i, "reason": reason}
            for i, reason in enumerate(("failure", "timeout"))
            if failure[i] or timeout[i]
        ]
        return obs, reward, failure, timeout, rows


@pytest.mark.parametrize("variant", WIDTH)
def test_precision_reset_cuts_only_the_ended_lane(variant):
    model, _ = build(variant)
    env, snapshot = EndingLanes(), {}
    args, final, _, _ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        policy_snapshot=snapshot,
        scene_levels=torch.tensor([0, WALK]),
    )
    assert not final.requires_grad
    obs, initial = args[:2]
    replay = {k: v for k, v in obs.items() if not k.startswith("_")}
    x = replay["proprio"].requires_grad_()
    failed, timeout = args[-2:]
    out, _, mirrored = model.sequence(
        replay, initial.requires_grad_(), failed | timeout
    )
    torch.testing.assert_close(out.mean, snapshot["old_mean"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out.state, final, atol=1e-6, rtol=1e-5)

    # Differentiate the second action in the new episode. Its first observation
    # must contribute, even when a different lane ends on this action.
    for lane, start in enumerate((3, 5)):
        for y in (out.mean, mirrored, *out.value.unbind(-1)):
            dx, dh = torch.autograd.grad(
                y[start + 1, lane].sum(), (x, initial), retain_graph=True
            )
            assert not dh.any()
            assert not dx[:, 1 - lane].any()
            assert not dx[:start, lane].any()
            assert dx[start, lane].any() and dx[start + 1, lane].any()
            assert not dx[start + 2 :, lane].any()


def test_odometry_bptt_can_cross_ppo_boundary_but_not_episode_reset():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        model = ResidualOdomGRU()
        # A newly initialized GRU has a zero-output layer.
        with torch.no_grad():
            model.head[-1].weight.normal_(std=0.1)
        x = torch.randn(128, 2, model.input_dim, requires_grad=True)
    reset = torch.zeros(128, 2, dtype=torch.bool)
    reset[63, 0] = True
    correction, _ = model(x, model.initial_state(2), reset)
    (dx,) = torch.autograd.grad(correction[65, 0].sum(), x)
    assert not dx[:63, 0].any()
    assert (dx[63:66, 0].abs().sum(-1) > 0).all()
    assert not dx[66:].any() and not dx[:, 1].any()


@pytest.mark.parametrize("gain", [0.0, 0.25])
def test_supervisor_carries_only_detached_live_lanes_after_update(gain):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(134)
        runtime = OdomRuntime(ResidualOdomGRU(), 2, gain)
    runtime.defer_shadow = gain == 0
    supervisor = OdomSupervisor(runtime)
    sensors = torch.ones(2, 44, requires_grad=True)
    stance = torch.ones(2, 4)
    yaw, pos = torch.zeros(2), torch.zeros(2, 3)
    displacement = torch.full_like(pos, 0.001)  # Bias against stationary truth.
    active = torch.ones(2, dtype=torch.bool)
    supervisor.observe(pos, yaw, torch.arange(2))
    for i in range(2):
        supervisor.begin()
        for _ in range(64):
            runtime.correct(sensors, stance, yaw, displacement, yaw, active)
            supervisor.observe(pos, yaw, None)
        if i == 0:
            assert supervisor.update()["odo_buffer_steps"] == 64
            continue
        # The reset after the last sample must survive deferred GRU replay.
        ids = torch.tensor([0])
        runtime.reset(ids)
        supervisor.observe(pos, yaw, ids)
        metrics = supervisor.update()
        assert metrics["odo_steps"] == 128 and metrics["odo_grad"] > 0
    supervisor.begin()
    assert not supervisor.start.requires_grad and not runtime.hidden.requires_grad
    assert not supervisor.start[:, 0].any() and supervisor.start[:, 1].any()
    assert sensors.grad is None
