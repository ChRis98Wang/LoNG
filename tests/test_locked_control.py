"""Sensor-only lock, replay and counterfactual execution checks without Isaac Lab."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.isaac import toy_train
from long_t1.lock import mirror_route
from long_t1.model import mirror_obs
from long_t1.odometry import foot_centres
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.shadow import Shadow
from long_t1.train import collect

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"


def settings(method="probability", mode="spatial"):
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(CONFIG))
    toy_train.configure_placement(cfg, method)
    toy_train.configure_control(cfg, mode)
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["camera"]["max_depth"] = 6.0
    cfg["train"].update(hidden=32, device="cpu", num_envs=2, epochs=1, minibatches=1)
    return cfg


def clock(p):
    return torch.tensor([[math.sin(p * math.tau), math.cos(p * math.tau)] * 4]).repeat(
        2, 1
    )


def example():
    obs = {
        "proprio": torch.zeros(2, 47),
        "goal": torch.zeros(2, 5),
        "timing": torch.zeros(2, 2),
        "grid": torch.zeros(2, 2, 40, 30),
        "phase": clock(0.90),
        "odom_pose": torch.zeros(2, 3),
        "foothold_map": torch.zeros(2, 4, 25, 2),
    }
    obs["proprio"][:, 8] = -1
    obs["foothold_map"][..., 1] = 1.0
    return obs


@torch.no_grad()
def force(m, index):
    h = m.placement
    sign = 1 if h.method == "probability" else -1
    b = h.predict.bias.view(4, 25)
    b.fill_(5.0 * sign)
    b[:, index] = -5.0 * sign


@torch.no_grad()
def test_turn_wrap_rest_refusal_and_privileged_fields():
    m = make_model(settings(), "cpu")
    force(m, 18)
    obs, state = example(), m.initial_actor_state(2)
    obs["foothold_map"][0] = 0  # blind -> persistent abstention
    obs["phase"] = clock(0.58)
    action, state = m.act(obs, state)
    first = state[-1, :, :20].reshape(2, 4, 5).clone()
    assert first[..., 0].all() and not first[0, :, 2].any() and first[1, :, 2].all()
    assert (first[1, :, 1] == 18).all()
    obs["foothold_map"][..., 1] = 1
    force(m, 6)
    obs["odom_pose"][:] = torch.tensor([0.03, -0.02, 0.25])
    obs["phase"] = clock(0.95)
    poisoned = dict(
        obs,
        **{
            k: torch.tensor(float("nan"))
            for k in (
                "terrain",
                "hazard",
                "feet",
                "placement_labels",
                "contact",
                "lock_route",
            )
        },
    )
    action, state2 = m.act(obs, state)
    torch.testing.assert_close(m.act(poisoned, state), (action, state2))
    assert torch.equal(state2[-1], state[-1])
    delta, decision = m.placement.feedback(first, obs, torch.zeros(2, 12))
    assert not delta[0].any() and delta[1].abs().max() <= 0.50
    xy = first[..., 3:] - obs["odom_pose"][:, None, :2]
    c, s = math.cos(0.25), math.sin(0.25)
    torch.testing.assert_close(decision[..., 4:], xy @ torch.tensor([[c, -s], [s, c]]))
    obs["phase"] = clock(0.08)
    _, state = m.act(obs, state2)
    assert state[-1].equal(state2[-1])
    obs["phase"] = clock(0.23)
    _, state = m.act(obs, state)
    assert not state[-1].any()
    obs["phase"] = clock(0.7)
    _, state = m.act(obs, state)
    assert (state[-1, :, 1:20:5] == 6).all()
    obs["phase"].zero_()
    assert not m.act(obs, state)[1][-1].any()


@torch.no_grad()
def test_opposite_30mm_commands_and_measured_joint_feedback():
    cfg = settings()
    m = make_model(cfg, "cpu")
    h = m.placement
    q0 = h.home.expand(2, 12)
    start = foot_centres(q0)[..., :2]
    target = start.clone()
    target[0, :, 1] += 0.03
    target[1, :, 1] -= 0.03
    route = torch.cat((torch.ones(2, 4, 3), target), -1)
    obs = example()
    delta, _ = h.feedback(route, obs, torch.zeros(2, 12))
    # This is instantaneous command FK at home, not simulated touchdown.
    step = delta * torch.tensor(cfg["robot"]["action_scale"]).repeat(4)
    centres = foot_centres(q0 + step)[..., :2]
    assert ((centres - start)[..., 1] * (target - start)[..., 1] > 0).all()
    obs["proprio"][:, 9:21] = step
    following, _ = h.feedback(route, obs, torch.zeros(2, 12))
    assert following.norm(dim=1).lt(delta.norm(dim=1)).all()


def test_reflection_and_control_resume_guard():
    cfg = settings()
    toy_train.configure_control(cfg, None, resuming=True)
    with pytest.raises(ValueError):
        toy_train.configure_control(cfg, "locked", resuming=True)
    with pytest.raises(ValueError):
        settings("direct")
    obs = example()
    obs["foothold_map"].normal_()
    obs["odom_pose"].normal_()
    torch.testing.assert_close(mirror_obs(mirror_obs(obs)), obs)
    route = torch.ones(2, 4, 5)
    route[:, :, 1] = torch.tensor([0, 7, 18, 19])
    assert mirror_route(route)[0, :, 1].tolist() == [7, 4, 15, 16]
    torch.testing.assert_close(mirror_route(mirror_route(route)), route)


class Rollout:
    """Two lanes with an asynchronous reset in the middle of a swing."""

    autoreset = True

    def __init__(self):
        self.tick = 0

    def observation(self):
        obs = example()
        obs["odom_pose"][:, 0] = self.tick * 0.004
        obs["proprio"][:, 0] = 0.2
        obs["phase"] = clock((0.76 + 0.033 * self.tick) % 1)
        obs.update(
            terrain=torch.zeros(2, 1, 40, 30),
            contact=torch.ones(2, 4),
            wide=torch.zeros(2, 1, 32, 32),
            remaining=torch.ones(2, 1),
            feet=torch.zeros(2, 4, 36),
            placement_labels=torch.zeros(2, 4, 25, 2),
        )
        obs["placement_labels"][..., 1] = 0.05
        obs["placement_labels"][..., :11, 0] = 1
        obs["placement_labels"][..., :11, 1] = -0.03
        return obs

    def step(self, action):
        self.tick += 1
        done = torch.tensor([False, self.tick == 3])
        info = [{"env": 1, "reason": "failure"}] if self.tick == 3 else []
        return self.observation(), torch.randn(2, 2), done, torch.zeros_like(done), info


@pytest.mark.parametrize("method", ["probability", "clearance"])
@pytest.mark.parametrize("mode", ["locked", "spatial"])
def test_rollout_ppo_replay_never_reselects_and_keeps_gradients(method, mode):
    torch.manual_seed(77)
    cfg = settings(method, mode)
    m = make_model(cfg, "cpu")
    force(m, 18)
    env, snap = Rollout(), {}
    args, final, _, _ = collect(
        env, m, m.initial_state(2), env.observation(), 64, "cpu", policy_snapshot=snap
    )
    obs, state, actions, logp = args[:4]
    done = args[-1] | args[-2]
    assert obs["lock_route"].shape == (64, 2, 4, 5)
    with torch.no_grad():
        raw = {k: v for k, v in obs.items() if k != "lock_route"}
        sequential = m.sequence(raw, state, done)[0]
        torch.testing.assert_close(sequential.state, final, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            sequential.mean, snap["old_mean"], atol=2e-6, rtol=2e-5
        )
        force(m, 6)
        assert not torch.allclose(
            m.sequence(raw, state, done)[0].mean, snap["old_mean"]
        )
        replay = m.sequence(obs, state, done)[0]
        torch.testing.assert_close(replay.mean, snap["old_mean"], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            replay.dist.log_prob(actions), logp, atol=1e-4, rtol=1e-5
        )
    opt = torch.optim.Adam(m.parameters(), lr=2e-5)
    metrics = update(m, opt, *args, **snap, cfg=toy_train.build_ppo_config(cfg))
    assert metrics["first_kl"] < 1e-5
    assert metrics["placement_action_grad"] > 0 and metrics["placement_head_grad"] > 0
    if mode == "spatial":
        assert metrics["spatial_head_grad"] > 0
    assert all(map(math.isfinite, metrics.values()))


@torch.no_grad()
def test_shadow_resets_memory_and_latch_and_checks_raw_visibility():
    cfg = settings()
    m = make_model(cfg, "cpu")
    s = Shadow(cfg, m, [3.0, 0, 0])
    args = ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], s.home, torch.zeros(12), torch.zeros(2))
    depth = torch.ones(190, 288)
    assert s.step(1.0, *args, depth_z=depth, exposure=1.0).isfinite().all()
    assert s.state.shape == (3, 1, 32)
    assert s.obs["foothold_map"].shape == (1, 4, 25, 2)
    assert s.obs["grid"][:, 1].any()
    with pytest.raises(ValueError, match="coverage"):
        s.step(1.02, *args, depth_z=depth * 0, exposure=1.02)
    s.reset([2.0, 0, 0])
    assert not s.state.any()
    assert s.step(2.0, *args) is None
    assert not s.camera.memory.query(
        s.odom.frames()[0], 2.0, m.placement.grid.neutral[None]
    )[1].any()
