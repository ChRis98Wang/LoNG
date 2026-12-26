"""Policy, training, and reset contracts for all four foothold methods."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.isaac import toy_train
from long_t1.isaac.placement_summary import aggregate
from long_t1.isaac.placement_tracking import TRACK_KEYS
from long_t1.placement import METHODS, SPAN, Lattice
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.shadow import Shadow

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"


def settings(method):
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(CONFIG))
    toy_train.configure_placement(cfg, method)
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["train"].update(hidden=32, device="cpu", num_envs=2, epochs=1, minibatches=1)
    cfg["camera"]["max_depth"] = 6.0
    return cfg


def observations(t=3, n=2):
    shapes = {
        "proprio": (47,),
        "goal": (5,),
        "phase": (8,),
        "timing": (2,),
        "grid": (2, 40, 30),
        "terrain": (1, 40, 30),
        "contact": (4,),
        "wide": (1, 32, 32),
        "remaining": (1,),
        "feet": (4, 36),
    }
    obs = {k: torch.randn(t, n, *shape) for k, shape in shapes.items()}
    angle = math.tau * 0.9
    obs["phase"][:] = torch.tensor([math.sin(angle), math.cos(angle)] * 4)
    return obs


def force_one_choice(head):
    """Fixed non-central proposals to verify that PPO reaches the residual."""
    with torch.no_grad():
        head.predict.weight.zero_()
        bias = head.predict.bias.view(4, -1)
        if head.method == "direct":
            bias[:] = torch.tensor([0.7, 0.3, 2.0])
        elif head.method == "clearance":
            bias.fill_(-0.5)
            bias[:, 18] = 0.8
        else:
            bias.fill_(2.0)
            bias[:, 18::25] = -2.0


@pytest.mark.parametrize("method", METHODS)
def test_actor_excludes_labels_and_replays_after_resets(method, tmp_path):
    cfg = settings(method)
    model = make_model(cfg, "cpu")
    assert model.risk_field is None and model.placement.method == method
    force_one_choice(model.placement)
    obs = observations()
    done = torch.tensor([[False, True], [False, False], [True, False]])
    init = model.initial_state(2)
    out, _, _ = model.sequence(obs, init, done)
    state = init[:2]
    for t in range(3):
        policy = {k: obs[k][t] for k in ("proprio", "goal", "grid", "phase", "timing")}
        mean, next_state = model.act(policy, state)
        poisoned = dict(
            policy, placement_labels=torch.tensor(float("nan")), terrain=torch.tensor(float("nan"))
        )
        torch.testing.assert_close(model.act(poisoned, state)[0], mean)
        torch.testing.assert_close(mean, out.mean[t], atol=2e-6, rtol=1e-5)
        state = next_state.masked_fill(done[t][None, :, None], 0)
    checkpoint = tmp_path / "latest.pt"
    torch.save({"config": cfg, "model": model.state_dict()}, checkpoint)
    replay = Shadow.load(checkpoint, [3.27, 0, 0])
    q = replay.home.flatten()
    target = replay.step(
        0.0,
        [0.0] * 3,
        [0, 0, -1],
        q,
        torch.zeros(12),
        torch.zeros(2),
        depth_z=torch.ones(190, 288),
        exposure=0.0,
    )
    assert target.shape == (12,) and target.isfinite().all()


@pytest.mark.parametrize("method", METHODS)
def test_auxiliary_and_action_have_distinct_gradient_paths(method):
    model = make_model(settings(method), "cpu")
    head = model.placement
    force_one_choice(head)
    y = torch.randn(3, 2, 32, requires_grad=True)
    phase = observations()["phase"]
    raw, delta = head(y, phase)
    assert 0 < delta.abs().max() <= 0.20
    assert not head(y, torch.zeros_like(phase))[1].any()
    delta.square().sum().backward()
    assert head.adjust.grad.abs().sum() > 0
    assert head.predict.weight.grad is None and y.grad is None
    model.zero_grad(set_to_none=True)
    labels = torch.zeros(3, 2, 4, 25, 3)
    labels[..., 1] = 0.05
    loss, _ = head.auxiliary_loss(raw, labels)
    loss.backward()
    assert head.predict.weight.grad.abs().sum() > 0 and head.adjust.grad is None


@pytest.mark.parametrize("method", METHODS)
def test_update_mixed_candidate_labels(method):
    torch.manual_seed(7)
    cfg = settings(method)
    m = make_model(cfg, "cpu")
    obs = observations()
    labels = torch.zeros(3, 2, 4, 25, 3 if method == "swing" else 2)
    labels[..., 1] = 0.05
    labels[..., :13, 0] = 1
    labels[..., :13, 1] = -0.03
    if method == "swing":
        labels[..., :18, 2] = 1
    obs["placement_labels"] = labels
    force_one_choice(m.placement)
    # Leave a non-zero pathway into the recurrent feature for the auxiliary gradient.
    with torch.no_grad():
        m.placement.predict.weight.normal_(std=0.001)
    init = m.initial_state(2)
    done = torch.zeros(3, 2, dtype=torch.bool)
    with torch.no_grad():
        out, _, _ = m.sequence(obs, init, done)
        actions = out.dist.sample()
    params = torch.optim.Adam(m.parameters(), lr=1e-4)
    metrics = update(
        m,
        params,
        obs,
        init,
        actions,
        out.dist.log_prob(actions),
        out.value,
        torch.randn_like(out.value),
        torch.zeros_like(out.value),
        done,
        done,
        cfg=toy_train.build_ppo_config(cfg),
    )
    assert metrics["placement_head_grad"] > 0 and metrics["placement_action_grad"] > 0
    assert metrics["placement_loss"] > 0 and metrics["placement_accept"] == 1
    assert all(math.isfinite(v) for v in metrics.values())
    assert m.encoder.shallow[0].weight.grad.abs().sum() > 0


def test_lattice_reference_and_no_candidate_fallback():
    grid = Lattice()
    poses = grid(torch.zeros(2, 47), torch.zeros(2, 5))
    assert poses.shape == (2, 4, 25, 2)
    torch.testing.assert_close(poses[0, :, 12], grid.neutral)
    labels = torch.zeros(2, 4, 25, 2)
    labels[0, :, :, 1] = 0.04
    index, valid = grid.reference_index(labels)
    assert valid[0].all() and not valid[1].any() and (index[0] == 12).all()
    for method in METHODS:
        head = make_model(settings(method), "cpu").placement
        raw = torch.zeros(2, 4, head.predict.out_features // 4)
        _, gate, _ = head.select(raw)
        assert not gate.any()
    # Two safe alternatives either side of an unsafe centre must not be averaged.
    head = make_model(settings("probability"), "cpu").placement
    raw = torch.full((2, 4, 25), 10.0)
    raw[..., [10, 14]] = -10
    shift, gate, _ = head.select(raw)
    torch.testing.assert_close(shift[..., 1].abs(), torch.full_like(gate, SPAN))
    assert (gate == 1).all()


def test_swept_path_rejects_obstructed_shortcut():
    raw = torch.full((1, 4, 50), 5.0)
    raw[..., [12, 13, 38]] = -5
    head = make_model(settings("swing"), "cpu").placement
    assert (head.select(raw)[2] == 13).all()
    head = make_model(settings("probability"), "cpu").placement
    assert (head.select(raw[..., :25])[2] == 12).all()


def test_resume_rejects_same_shape_different_semantics():
    cfg = settings("probability")
    toy_train.configure_placement(cfg, None, resuming=True)
    assert cfg["placement"]["method"] == "probability"
    with pytest.raises(ValueError, match="Cannot change"):
        toy_train.configure_placement(cfg, "clearance", resuming=True)
    cfg["placement"]["schema"] = "wrong"
    with pytest.raises(ValueError, match="Incompatible"):
        make_model(cfg, "cpu")


def test_use_step_weighted_metrics_and_explicit_counts():
    empty = dict.fromkeys(TRACK_KEYS, 0)
    assert "placement_error_mm" not in aggregate([empty])
    a = dict(zip(TRACK_KEYS, [2, 0.02, 2, 1, 5, 4, 1, 2]))
    b = dict(zip(TRACK_KEYS, [1, 0.07, 0, 0, 2, 1, 0, 0]))
    summary = aggregate([a, b])
    assert summary["placement_error_mm"] == pytest.approx(30)
    assert summary["placement_coverage"] == pytest.approx(3 / 5)
    assert summary["placement_clean_per_moving"] == pytest.approx(1 / 5)
    assert summary["placement_hit_rate_2cm"] == pytest.approx(2 / 3)
    assert summary["placement_swing_contact_rate"] == pytest.approx(1 / 7)


def test_manager_placement_labels_timeout_reset_and_positive_examples():
    pytest.importorskip("isaaclab")
    from long_t1.isaac.toy_register import launch_toy
    from long_t1.run import setup

    cfg = settings("swing")
    cfg["toy"]["scene"]["name"] = "toy_l11_96"
    setup("cpu", 1, 19)
    with launch_toy(cfg, 19) as env:
        obs, _ = env.reset()
        state = env.command_manager.get_term("goal").state
        assert set(obs["policy"]) == {"proprio", "phase", "goal", "timing", "grid"}
        assert "hazard" not in obs["critic"]
        assert obs["critic"]["placement_labels"].shape == (2, 4, 25, 3)
        # Deliberate geometry probe in one lane only, never used for training.
        ids = torch.tensor([0])
        robot = state._robot
        pose = robot.data.root_link_pose_w.torch[ids].clone()
        i = state.boxes[0, :, 4].argmax()
        pose[:, :2] += state.boxes[0, i, :2] - state.foot_pos[0, 0, :2]
        pose[:, 2] += state.boxes[0, i, 4] - 0.012
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.sim.forward()
        state.limit[:] = 2
        obs, reward, _, _, info = env.step(torch.zeros(2, 12))
        torch.testing.assert_close(reward, info["reward_channels"].sum(-1))
        labels = obs["critic"]["placement_labels"]
        assert labels[0, 0, :, 0].max() > 0.5 and not labels[1, :, :, 0].any()
        assert (labels[..., 2] >= labels[..., 0]).all()
        obs, _, _, timeout, info = env.step(torch.zeros(2, 12))
        assert timeout[1] and len(info["episodes"]) == 2
        assert all(k in info["episodes"][0] for k in TRACK_KEYS)
        assert not obs["critic"]["placement_labels"][..., 0].any()
        assert not state.placement.totals().any()
