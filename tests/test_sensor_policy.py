"""Sensor contract, batched geometry and real ManagerBasedRLEnv regressions."""

from pathlib import Path
import pytest
import torch

from long_t1.isaac.foothold import HeightIndex, trot_rate
from long_t1.isaac.frames import HeadToF
from long_t1.isaac.task import elevation
from long_t1.isaac.world import specification
from long_t1.odometry import foot_centres
from long_t1.run import setup, make_model, load_config
from long_t1.shadow import Shadow

ROOT = Path(__file__).resolve().parents[1]


def settings():
    if (ROOT / "configs/toy_isaac.yaml").exists():
        from long_t1.isaac.toy_train import build_long_cfg_from_toy_yaml, load_settings

        cfg = build_long_cfg_from_toy_yaml(load_settings(ROOT / "configs/toy_isaac.yaml"))
    else:
        from long_t1.isaac.pure_toy_trot_train import _deep_merge, _load_settings

        cfg = _deep_merge(load_config(), _load_settings(ROOT / "configs/t1_pure_toy_trot.toml"))
        cfg["task"]["scene"] = "toy"
    cfg["train"].update(device="cpu", num_envs=2, hidden=32)
    cfg["camera"]["max_depth"] = 6.0
    cfg["actor_schema"] = "t1-odo-z-v1"
    return cfg


def test_index_and_layout():
    if "toy" in settings():
        from long_t1.isaac.toy_world import toy_courses, TOY_SCENES, TOY_COUNTS

        y, boxes, n = toy_courses("curriculum", 2026)
        assert n == 12 and list(y) == list(range(-88, 89, 16))
        boxes = torch.from_numpy(boxes)
        for i, k in enumerate(TOY_SCENES):
            assert (boxes[i, :, 4] > 0).sum() == TOY_COUNTS[i]
            torch.testing.assert_close(boxes[i], torch.from_numpy(toy_courses(k, 2026)[1][0]))
    else:
        from long_t1.isaac.world import courses

        _, boxes, n = courses("curriculum", 2026)
        assert n == 7
    toys = boxes[-1][boxes[-1, :, 4] > 0]
    overlap = ((toys[:, None, :2] - toys[None, :, :2]).abs() < toys[:, None, 2:4] + toys[None, :, 2:4]).all(
        -1
    )
    assert torch.equal(overlap, torch.eye(len(toys), dtype=torch.bool))
    xy = torch.cat((torch.rand(n, 1024, 2) * 8 - 4, boxes[:, :, :2], boxes[:, :, :2] + boxes[:, :, 2:4]), 1)
    actual = HeightIndex(boxes, "cpu").height(torch.arange(n), xy)
    torch.testing.assert_close(actual, elevation(boxes, xy))


def test_trot_requires_the_expected_diagonal():
    from types import SimpleNamespace

    force = torch.tensor([[10, 0, 0, 10], [10, 10, 10, 10], [10, 10, 0, 0], [0, 10, 10, 0]])
    phase = SimpleNamespace(activity=torch.ones(4), stance=torch.tensor([[1.0, 0.0, 0.0, 1.0]]).expand(4, 4))
    rates = trot_rate(force, phase, dict(trot_support_weight=1.0, anti_bound_pace_weight=1.0))
    assert rates.tolist() == [1.0, 0.0, -1.0, 0.0]


def test_shadow_uses_only_measurements_and_rejects_bad_time():
    cfg = settings()
    setup("cpu", 1, 47)
    m = make_model(cfg, "cpu")
    replay = Shadow(cfg, m, [3.27, 0.1, 0])
    q = torch.tensor(specification()[1])
    inputs = ([0.0] * 3, [0.0, 0.0, -1.0], q, torch.zeros(12), torch.zeros(2))
    depth = torch.ones(190, 288)
    for t in range(12):
        packet = dict(depth_z=depth, exposure=t * 0.02) if t % 5 == 0 else {}
        target = replay.step(t * 0.02, *inputs, **packet)
        assert target.shape == (12,) and target.isfinite().all()
        assert replay.obs["timing"][0, 1] == float(t % 5 == 0)
        assert replay.obs["proprio"][0, :3].abs().max() == 0.0
    with pytest.raises(ValueError):
        replay.step(0.24, *inputs, depth_z=depth, exposure=0.10)
    with pytest.raises(RuntimeError):
        replay.step(0.26, *inputs)
    replay.reset([3.27, 0.1, 0])
    with pytest.raises(ValueError):
        replay.step(0.0, *inputs, depth_z=depth.T, exposure=0.0)


def test_ten_hz_and_delayed_frames_cannot_cross_reset():
    cfg = settings()
    camera = HeadToF(cfg, 2, "cpu", False)
    camera.lag[:] = 3
    calls = []
    body = torch.eye(4).repeat(2, 1, 1)
    sensor = body.clone()
    sensor[:, :3, :3] = camera.optical

    def source():
        calls.append(True)
        return torch.ones(2, 190, 288), sensor

    for tick in range(11):
        if tick == 2:
            camera.reset(torch.tensor([0]))
        _, timing, _ = camera.sample(source, body, sensor, body)
        if tick == 3:
            assert timing[:, 1].tolist() == [0.0, 1.0]
        if tick == 8:
            assert timing[:, 1].tolist() == [1.0, 1.0]
    assert len(calls) == 3


def test_manager_real_toy_hit_timeout_and_dr():
    pytest.importorskip("isaaclab")
    cfg = settings()
    if "toy" in cfg:
        from long_t1.isaac.toy_register import launch_toy as launch
    else:
        from long_t1.isaac.pure_toy_trot_register import launch_pure_toy_trot as launch
    setup("cpu", 1, 42)
    with launch(cfg, 42) as env:
        obs, _ = env.reset()
        s = env.command_manager.get_term("goal").state
        assert set(obs["policy"]) == {"proprio", "goal", "phase", "grid", "timing"}
        assert "clean_grid" in obs["critic"]
        r = s._robot
        assert not torch.equal(r.data.body_mass.torch, s.dr.mass)
        torch.testing.assert_close(
            foot_centres(r.data.joint_pos.torch[:, s.legs]), s.foot_pos - s.pos[:, None], atol=2e-5, rtol=0.0
        )
        # Force one front foot into a toy. The other world should report floor contact only.
        ids = torch.tensor([0])
        root = r.data.root_link_pose_w.torch[ids].clone()
        i = s.boxes[0, :, 4].argmax()
        root[:, :2] += s.boxes[0, i, :2] - s.foot_pos[0, 0, :2]
        root[:, 2] += s.boxes[0, i, 4] - 0.012
        r.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
        env.sim.forward()
        s.limit[:] = 1
        obs, scalar, term, trunc, extras = env.step(torch.zeros(2, 12))
        torch.testing.assert_close(scalar, extras["reward_channels"].sum(-1))
        assert "final_obs" in extras and len(extras["episodes"]) == 2 and trunc[1]
        rows = sorted(extras["episodes"], key=lambda row: row["env"])
        assert rows[0]["toy_events"] == 1 and rows[0]["toy_peak_n"] > 0
        assert rows[1]["toy_events"] == 0 and rows[1]["reason"] == "timeout"
        assert not s.signals.events.any()
        assert not obs["policy"]["grid"].any()
        if "toy" in cfg:
            assert s.curriculum._window_total == 2


def test_risk_moves_with_kinematics_and_starts_neutral():
    cfg = settings()
    m = make_model(cfg, "cpu")
    head = m.risk_field
    proprio = torch.zeros(1, 47)
    proprio[:, 8] = -1
    phase = torch.zeros(1, 8)
    uv = head.foot_grid(proprio, phase)
    assert uv.shape == (1, 4, 1, 2)
    assert uv[0, 0, 0, 0] > 0 > uv[0, 1, 0, 0]
    proprio[0, 10] += 0.2
    changed = head.foot_grid(proprio, phase)
    assert abs(changed[0, 0, 0, 1] - uv[0, 0, 0, 1]) > 0.05
    torch.testing.assert_close(uv[:, 1:], changed[:, 1:])
    assert not head.residual.weight.any()
