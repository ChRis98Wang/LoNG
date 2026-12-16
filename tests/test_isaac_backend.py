"""Run this file in the Isaac Lab interpreter to exercise real Newton physics."""

from pathlib import Path

import pytest
import torch

from long_t1.isaac import TASK_ID
from long_t1.isaac.env import PPOAdapter, rotate
from long_t1.isaac.launcher import launch
from long_t1.isaac.world import courses, specification
from long_t1.run import load_config, make_model, setup
from long_t1.terrain import SCENES
from long_t1.train import collect

ROOT = Path(__file__).resolve().parents[1]


def test_isaac_coordinates_and_lanes():
    quat = torch.tensor([[0.0, 0.0, 2**-0.5, 2**-0.5]])
    vec = torch.tensor([[1.0, 0.0, 0.0]])
    y = torch.tensor([[0.0, 1.0, 0.0]])
    torch.testing.assert_close(rotate(quat, vec), y)
    torch.testing.assert_close(rotate(quat, y, inverse=True), vec)
    offsets, boxes, n = courses("curriculum", 1)
    assert n == 6 and (offsets[:, 1].diff() == 16.0).all()
    for i, scene in enumerate(SCENES):
        fixed, other, count = courses(scene, 1)
        assert count == 1 and (fixed == 0).all()
        torch.testing.assert_close(boxes[i], other[i])
    names, home, limits = specification()
    assert names[0] == "FL_HIP_ROLL_Joint" and names[-1] == "RR_KNEE_Joint"
    assert all(lo < angle < hi for (lo, hi), angle in zip(limits, home))


def test_lab_reset_bootstrap_replay_and_contact(monkeypatch):
    pytest.importorskip("isaaclab", reason="Isaac Lab 3.0 optional")
    import gymnasium as gym
    from isaaclab.envs import DirectRLEnv
    from isaaclab.sensors import RayCasterCameraCfg

    cfg = load_config(ROOT / "configs/t1.toml")
    cfg["train"].update(num_envs=2, device="cpu", hidden=32)
    cfg["camera"].update(drop_prob=0.0, noise_std=0.0, delay_steps=1)
    setup("cpu", 1, 42)
    with launch(cfg, 42) as raw:
        assert isinstance(raw, DirectRLEnv)
        assert raw.spec.id == gym.spec(TASK_ID).id
        assert raw.step_dt == pytest.approx(0.02)
        assert raw.cfg.compute_final_obs
        camera = raw.scene["tof_main"]
        assert isinstance(camera.cfg, RayCasterCameraCfg)
        assert camera.cfg.prim_path.endswith("/Robot/BASELINK/tof_main")
        assert camera.image_shape == (42, 72)
        env = PPOAdapter(raw)
        obs = env.reset()
        robot = raw.scene["robot"]
        torch.testing.assert_close(robot.data.joint_pos.torch[:, raw.legs], raw.home.expand(2, -1))
        torch.testing.assert_close(obs["clean_proprio"][:, 6:9], raw.down)
        assert obs["grid"].sum() == 0
        assert obs["proprio"].shape == (2, 47)
        assert obs["phase"].shape == (2, 8)
        assert camera.frame.tolist() == [1, 1]
        torch.testing.assert_close(
            camera.data.pos_w.torch - raw.origin, torch.tensor([[0.286, 0.0, 0.386]]).expand(2, -1)
        )
        forward = torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1)
        axis = rotate(camera.data.quat_w_world.torch, forward)
        torch.testing.assert_close(axis, torch.tensor([[0.99144486, 0.0, -0.13052619]]).expand(2, -1))

        # One exposure every five policy steps, delivered one step later.
        zero = torch.zeros(2, 12)
        for tick in range(1, 6):
            groups, reward, term, trunc, extras = raw.step(zero)
            assert not (term | trunc).any()
            assert set(groups) == {"policy", "critic"}
            assert set(groups["policy"]) == {"proprio", "goal", "phase", "grid", "timing"}
            assert set(groups["critic"]) == {
                "clean_proprio",
                "clean_goal",
                "terrain",
                "wide",
                "feet",
                "contact",
                "remaining",
            }
            assert reward.shape == (2,) and extras["reward_channels"].shape == (2, 2)
            torch.testing.assert_close(reward, extras["reward_channels"].sum(-1))
            assert not extras["episodes"]
            assert camera.frame.tolist() == [1 + tick // 5] * 2
            assert groups["policy"]["timing"][:, 1].tolist() == [float(tick == 1)] * 2

        # Deliver the second exposure and reset only row 1 on the very same step.
        raw.curriculum.level = 1
        raw.limit[1] = 6
        reloaded, _, term, trunc, rows = env.step(zero)
        assert not term.any() and trunc.tolist() == [False, True]
        assert len(rows) == 1 and rows[0]["env"] == 1 and rows[0]["reason"] == "timeout"
        assert raw.levels.tolist() == [0, 1]
        assert raw.episode_length_buf.tolist() == [6, 0]
        assert raw.camera._tick == 6
        assert camera.frame.tolist() == [2, 0]
        final = env.final_obs
        assert (final["contact"] * 100 > 5).all()
        assert (final["timing"][:, 1] == 1).all()
        assert (final["grid"][:, 1].mean((1, 2)) > 0.1).all()
        assert final["remaining"][1] == 0 and reloaded["remaining"][1] == 1
        for key in final:
            torch.testing.assert_close(reloaded[key][0], final[key][0])
        assert reloaded["grid"][1].sum() == 0
        assert reloaded["terrain"][1].amax() > 0.7
        for _ in range(5):
            reloaded, _, term, trunc, _ = env.step(zero)
            assert not (term | trunc).any()
            assert env.final_obs is None
        assert reloaded["grid"][1, 0].amax() > 0.3
        assert camera.frame.tolist() == [3, 1]

        # Record the real terminal snapshot to independently recompute both bootstrap values.
        snapshots = []
        original_step = env.step

        def capture(action):
            result = original_step(action)
            if env.final_obs is not None:
                snapshots.append({k: v[1:2].clone() for k, v in env.final_obs.items()})
            return result

        raw.limit[1] = raw.episode_length_buf[1] + 1
        m = make_model(cfg, "cpu")
        with monkeypatch.context() as patch:
            patch.setattr(env, "step", capture)
            batch, _, _, rows = collect(env, m, m.initial_state(2), reloaded, 3, "cpu")
        assert len(rows) == 1 and rows[0]["reason"] == "timeout"
        assert batch[8].tolist() == [[False, True], [False, False], [False, False]]
        assert batch[0]["remaining"][1, 1] == 1.0
        assert len(snapshots) == 1 and snapshots[0]["remaining"].item() == 0.0
        state_at_timeout = m(reloaded, batch[1]).state[:, 1:2]
        torch.testing.assert_close(m.values(snapshots[0], state_at_timeout)[0], batch[6][0, 1])
        replay = m.sequence(batch[0], batch[1], batch[7] | batch[8])[0]
        torch.testing.assert_close(replay.value, batch[4])
        assert all(t.isfinite().all() for t in batch[0].values())

        # A post seen by tof_main must also be present in the physical scene.
        idx = torch.tensor([1])
        pose = robot.data.default_root_pose.torch[idx].clone()
        pose[0, :3] += raw.origin[1]
        # The horizontal nose cylinder reaches 0.285 m in front of the root.
        pose[0, 0] += raw.boxes[1, 0, 0] - raw.boxes[1, 0, 2] - 0.28
        pose[0, 1] += raw.boxes[1, 0, 1]
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=idx)
        raw.sim.forward()
        raw.scene.write_data_to_sim()
        raw.sim.step(render=False)
        raw.scene.update(raw.physics_dt)
        normals = raw.scene["contact_sensor"].data.net_normal_forces_w.torch
        assert normals[1, raw.others].norm(dim=-1).max() > 5
        assert normals[0, raw.others].norm(dim=-1).max() < 5


def test_manual_reset_and_relaunch_with_new_geometry():
    """Repeated evaluations can retain a Python reference to the previously closed task."""
    pytest.importorskip("isaaclab", reason="Isaac Lab 3.0 optional")
    cfg = load_config(ROOT / "configs/t1.toml")
    cfg["train"].update(num_envs=2, device="cpu")
    cfg["camera"].update(drop_prob=0.0, noise_std=0.0, delay_steps=0)
    setup("cpu", 1, 42)
    with launch(cfg, 42) as first:
        first.reset()
        first.step(torch.zeros(2, 12))
        obs, extras = first.reset()
        assert not first.curriculum.results
        assert not extras.get("episodes") and "final_obs" not in extras
        assert first.episode_length_buf.tolist() == [0, 0]
        assert obs["policy"]["timing"][:, 1].tolist() == [1, 1]
        assert obs["policy"]["grid"][:, 0].abs().max() < 1e-4

    # Isaac Lab caches ray meshes by USD path and device. A retained first
    # environment must not leave the second task looking at the previous course.
    cfg["task"]["scene"] = "post"
    with launch(cfg, 42) as second:
        obs, _ = second.reset()
        assert (obs["critic"]["terrain"].amax((1, 2, 3)) > 0.7).all()
        assert (obs["policy"]["grid"][:, 0].amax((1, 2)) > 0.3).all()
