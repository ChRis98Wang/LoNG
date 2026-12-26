"""Tests for the training sensor without Isaac Lab or a renderer."""
import math

import pytest
import torch

from long_t1.isaac.tof import TensorToF, _ranges


def config(**camera):
    params = dict(width=1, height=1, xyz=[.025, .025, 0.], pitch_deg=45.,
                  fov_x=87., fov_y=58., nominal_height=.4, min_depth=.1,
                  max_depth=5., max_age=.3)
    params.update(camera)
    return {"camera": params, "train": {"seed": 42}}


def inputs(n=1):
    return (torch.tensor([[0., 0., .4]]).repeat(n, 1),
            torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
            torch.zeros(n, 0, 5))


def test_slab_occlusion_and_parallel_boundary():
    # The y-parallel slab boundary is a hit. A ray running beside it misses.
    origin = torch.tensor([[0., 0., .4], [0., -.01, .4]])
    rays = torch.tensor([[[1., 0., 0.], [0., 0., -1.], [0., 0., 1.],
                          [1., 0., -.5]]]).repeat(2, 1, 1)
    boxes = torch.tensor([[[.95, 0., .1, .2, .5], [.5, .1, .1, .1, .6],
                           [.2, 0., .1, .1, 0.]]]).repeat(2, 1, 1)
    expected = torch.tensor([[.4, .4, torch.inf, .4], [.85, .4, torch.inf, .8]])
    torch.testing.assert_close(_ranges(origin, rays, boxes), expected)


def test_main_only_axial_vs_radial_depth_and_clipping():
    cfg = config(width=2, height=1, pitch_deg=0., fov_x=90.)
    cfg["isaac"] = {"camera_name": "tof_other"}
    with pytest.raises(ValueError, match="tof_main"):
        TensorToF(cfg, 1, "cpu")
    cfg["isaac"] = {"camera_name": "tof_main"}
    pos, quat, _ = inputs()
    boxes = torch.tensor([[[.625, 0., .1, 1., .9]]])
    axial = TensorToF(cfg, 1, "cpu")
    radial = TensorToF({**cfg, "isaac": {"depth_mode": "radial"}}, 1, "cpu")
    a, _ = axial.update(pos, quat, boxes)
    r, _ = radial.update(pos, quat, boxes)
    torch.testing.assert_close(a, r)
    assert a[0, 1].sum() == 2
    torch.testing.assert_close(axial.sensor._depth, torch.full((1, 1, 2), .5))
    torch.testing.assert_close(radial.sensor._depth, torch.full((1, 1, 2), math.sqrt(.3125)))
    cfg["camera"]["max_depth"] = .51
    a, _ = TensorToF(cfg, 1, "cpu").update(pos, quat, boxes)
    cfg["isaac"]["depth_mode"] = "radial"
    r, _ = TensorToF(cfg, 1, "cpu").update(pos, quat, boxes)
    assert a[0, 1].sum() == 2 and not r.any()


def test_timing_motion_partial_reset_and_repeat_projection():
    camera = TensorToF(config(delay_steps=1), 2, "cpu")
    pos, quat, boxes = inputs(2)
    grid, _ = camera.update(pos, quat, boxes)
    assert not grid.any()
    pos[:, 0] += .10
    pos[:, 2] += .05
    grid, timing = camera.update(pos, quat, boxes)
    assert grid[1, 1, 14, 15] == 1
    assert grid[1, 0, 14, 15].item() == pytest.approx(-.05, abs=1e-6)
    torch.testing.assert_close(timing, torch.tensor([[.02, 1.], [.02, 1.]]))
    camera.reset(torch.tensor([0]))
    for _ in range(2):
        after, stamp = camera.observe(pos, quat)
        assert not after[0].any()
        torch.testing.assert_close(after[1], grid[1])
        torch.testing.assert_close(stamp, torch.tensor([[.30, 0.], [.02, 1.]]))
    for tick in range(2, 7):
        grid, timing = camera.update(pos, quat, boxes)
        assert bool(grid[0].any()) == (tick == 6)
        assert bool(grid[1].any())
        assert timing[:, 1].tolist() == [float(tick == 6)] * 2


def test_reset_cancels_inflight_exposures_expiration_and_drops():
    camera = TensorToF(config(delay_steps=6, max_age=.13), 2, "cpu")
    args = inputs(2)
    for tick in range(17):
        if tick == 6:
            camera.reset(torch.tensor([0]))
        # A trainer may collect in inference mode and reset outside of it.
        with torch.inference_mode():
            grid, timing = camera.update(*args)
        good = [tick == 16, tick in (6, 11, 16)]
        assert grid[:, 1].sum((1, 2)).bool().tolist() == good
        assert timing[:, 1].bool().tolist() == good
    dropped = TensorToF(config(drop_prob=1.), 2, "cpu")
    grid, timing = dropped.update(*args)
    assert not grid.any() and not timing[:, 1].any()


def test_tof_main_geometry_and_mask_isolation():
    cfg = config(width=72, height=42, xyz=[.286, 0., -.014], pitch_deg=7.5, min_depth=.25)
    camera = TensorToF(cfg, 3, "cpu")
    pos, quat, _ = inputs(3)
    quat[1].zero_()
    pos[2, 1] = torch.nan
    grid, timing = camera.update(pos, quat, torch.zeros(3, 5, 5))
    assert grid.shape == (3, 2, 40, 30)
    assert grid.isfinite().all()
    assert grid[0, 1].sum() == 346
    assert grid[0, 1, :27, 5:25].sum() == 60
    assert not grid[1:].any()
    torch.testing.assert_close(timing, torch.tensor([[0., 1.], [.3, 0.], [.3, 0.]]))


def test_seeded_noise_and_chunking():
    cfg = config(noise_std=.01)
    pos, quat, _ = inputs(4)
    boxes = torch.zeros(4, 5, 5)
    first = TensorToF(cfg, 4, "cpu")
    first._budget = 5
    a, _ = first.update(pos, quat, boxes)
    second = TensorToF(cfg, 4, "cpu")
    second._budget = 5
    b, _ = second.update(pos, quat, boxes)
    torch.testing.assert_close(a, b)
    assert a[:, 0].std() > 0
    cfg["train"]["seed"] += 1
    c, _ = TensorToF(cfg, 4, "cpu").update(pos, quat, boxes)
    assert not torch.equal(a, c)


def test_radial_matches_mujoco_rays_and_grids_across_all_scenes():
    mj = pytest.importorskip("mujoco")
    import numpy as np
    from long_t1.camera import CameraBatch
    from long_t1.terrain import layout, model_for, SCENES, MAX_TOY_BOXES

    cfg = config(width=72, height=42, xyz=[.286, 0., -.014], pitch_deg=7.5, min_depth=.25)
    cfg["isaac"] = {"depth_mode": "radial"}
    models, data = [], []
    n = 2 * len(SCENES)
    poses = np.tile(np.eye(4), (n, 1, 1))
    pos, quat, _ = inputs(n)
    boxes = torch.zeros(n, MAX_TOY_BOXES, 5)
    for i in range(n):
        name, seed = SCENES[i // 2], (3, 9)[i % 2]
        m = model_for(name, seed, 80, 4)
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0)
        if seed == 9:
            d.qpos[:3] = (.013, -.028, .375)
            d.qpos[3:7] = (.976, .08, .03, .115)
            d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        mj.mj_forward(m, d)
        models.append(m)
        data.append(d)
        pos[i] = torch.tensor(d.qpos[:3])
        quat[i] = torch.tensor(d.qpos[3:7])
        scene = layout(name, seed)
        boxes[i, :len(scene)] = torch.tensor(scene)
        rot = d.body("BASELINK").xmat.reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        poses[i, :2, :2] = [[c, -s], [s, c]]
        poses[i, :3, 3] = d.qpos[:3]
    cpu = CameraBatch(n, **cfg["camera"])
    sensor = TensorToF(cfg, n, "cpu")
    sensor._budget = 72 * 42 * 5 * 2  # Exercise multiple chunks.
    ref, _ = cpu.step(models, data, [0] * n, poses)
    grid, _ = sensor.update(pos, quat, boxes)
    torch.testing.assert_close(sensor.sensor._depth, cpu.sensor._depth, atol=2e-6, rtol=0)
    torch.testing.assert_close(grid, ref, atol=2e-6, rtol=0)
