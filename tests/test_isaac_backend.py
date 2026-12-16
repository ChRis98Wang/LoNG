"""Run this file in the Isaac Lab interpreter to exercise real Newton physics."""
from pathlib import Path
import pytest
import torch

from long_t1.isaac.env import IsaacT1Env, rotate
from long_t1.isaac.world import courses, launch, specification
from long_t1.run import load_config, make_model, setup
from long_t1.terrain import SCENES
from long_t1.train import collect

ROOT = Path(__file__).resolve().parents[1]


def test_isaac_coordinates_and_lanes():
    quat = torch.tensor([[0., 0., 2**-.5, 2**-.5]])
    vec = torch.tensor([[1., 0., 0.]])
    y = torch.tensor([[0., 1., 0.]])
    torch.testing.assert_close(rotate(quat, vec), y)
    torch.testing.assert_close(rotate(quat, y, inverse=True), vec)
    offsets, boxes, n = courses("curriculum", 1)
    assert n == 6 and (offsets[:, 1].diff() == 16.).all()
    for i, scene in enumerate(SCENES):
        fixed, other, count = courses(scene, 1)
        assert count == 1 and (fixed == 0).all()
        torch.testing.assert_close(boxes[i], other[i])
    names, home, limits = specification()
    assert names[0] == "FL_HIP_ROLL_Joint" and names[-1] == "RR_KNEE_Joint"
    assert all(lo < angle < hi for (lo, hi), angle in zip(limits, home))


def test_lab_reset_bootstrap_replay_and_contact():
    pytest.importorskip("isaaclab", reason="Isaac Lab 3.0 optional")
    cfg = load_config(ROOT / "configs/t1.toml")
    cfg["train"].update(num_envs=2, device="cpu", hidden=32)
    cfg["camera"].update(drop_prob=0., noise_std=0.)
    setup("cpu", 1, 42)
    with launch(cfg) as world:
        env = IsaacT1Env(cfg, world, seed=42)
        obs = env.reset()
        torch.testing.assert_close(world.robot.data.joint_pos.torch[:, world.legs],
                                   world.home.expand(2, -1))
        torch.testing.assert_close(obs["clean_proprio"][:, 6:9], env.down)
        assert obs["grid"].sum() == 0
        assert obs["proprio"].shape == (2, 47)
        assert obs["phase"].shape == (2, 8)
        for _ in range(6):
            obs, _, term, trunc, _ = env.step(torch.zeros(2, 12))
            assert not (term | trunc).any()
        assert (env.force > 5).all()
        assert (obs["timing"][:, 1] == 1).all()
        assert (obs["grid"][:, 1].mean((1, 2)) > .1).all()
        env.curriculum.level = 1
        reloaded = env.reset(torch.tensor([False, True]))
        assert env.levels.tolist() == [0, 1]
        for key in obs:
            torch.testing.assert_close(reloaded[key][0], obs[key][0])
        assert reloaded["grid"][1].sum() == 0
        assert reloaded["terrain"][1].amax() > .7
        assert env.ticks.tolist() == [6, 0]
        for _ in range(5):
            reloaded, _, term, trunc, _ = env.step(torch.zeros(2, 12))
            assert not (term | trunc).any()
        assert reloaded["grid"][1, 0].amax() > .3
        env.limit[1] = env.ticks[1]+1
        m = make_model(cfg, "cpu")
        batch, _, _, rows = collect(env, m, m.initial_state(2), reloaded, 3, "cpu")
        assert len(rows) == 1 and rows[0]["reason"] == "timeout"
        assert batch[8][0].tolist() == [False, True]
        assert batch[0]["remaining"][1, 1] == 1.
        replay = m.sequence(batch[0], batch[1], batch[7] | batch[8])[0]
        torch.testing.assert_close(replay.value, batch[4])
        assert all(t.isfinite().all() for t in batch[0].values())

        # Move one torso just into the post seen by the analytic ToF. The
        # collision must exist in the physical scene as well as in the grid.
        idx = torch.tensor([1])
        pose = world.robot.data.default_root_pose.torch[idx].clone()
        pose[0, :3] += world.origin[1]
        # The horizontal nose cylinder reaches 0.285 m in front of the root.
        pose[0, 0] += env.boxes[1, 0, 0] - env.boxes[1, 0, 2] - .28
        pose[0, 1] += env.boxes[1, 0, 1]
        world.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=idx)
        world.sim.forward()
        world.scene.write_data_to_sim()
        world.sim.step(render=False)
        world.scene.update(world.dt)
        normals = world.contacts.data.net_normal_forces_w.torch
        assert normals[1, world.others].norm(dim=-1).max() > 5
        assert normals[0, world.others].norm(dim=-1).max() < 5
