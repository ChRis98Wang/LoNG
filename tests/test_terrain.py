"""Geometry checks independent of the controller and learning algorithm."""

import mujoco as mj
import numpy as np
import pytest

from long_t1.terrain import SCENES, elevation, layout, model_for, sample_goal


@pytest.mark.parametrize("name", SCENES)
def test_static_rays_match_privileged_height_and_pd(name):
    seed = 47
    boxes = layout(name, seed)
    model = model_for(name, seed, 40, 0.5)
    assert model_for(name, seed, 40, 0.5) is model
    assert model.opt.timestep == 0.001
    assert model.nu == 12
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], 40)
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], -0.5)
    np.testing.assert_array_equal(model.geom_group, model.geom_bodyid != 0)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.empty(1, dtype=np.int32)
    # Ray through the robot as well as the centre and exterior of each box.
    pts = np.vstack(([0, 0], boxes[:, :2], boxes[:, :2] + boxes[:, 2:4] + 0.01))
    for xy in pts:
        dist = mj.mj_ray(model, data, np.r_[xy, 2.0], np.array([0., 0., -1.]),
                         group, True, -1, gid)
        assert gid[0] >= 0
        assert 2.0 - dist == pytest.approx(elevation(boxes, xy).item(), abs=1e-8)


@pytest.mark.parametrize("name", SCENES)
def test_reproducible_layout_clear_goal_and_reachable_detour(name):
    rng = np.random.default_rng(99)
    for seed in range(20):
        boxes = layout(name, seed)
        np.testing.assert_array_equal(boxes, layout(name, seed))
        assert boxes.shape[1:] == (5,)
        goal = sample_goal(name, rng)
        assert np.linalg.norm(goal[:2]) < 5 and abs(goal[2]) <= np.pi
        # Construct a swept path with generous clearance around every course.
        # It is only a test witness; the policy has no intermediate targets.
        waypoints = [[0, 0], [-1.4, 0], [-1.4, 1.65], [goal[0], 1.65], goal[:2]]
        path = np.linspace(waypoints[:-1], waypoints[1:], 100)
        expanded = boxes.copy()
        expanded[:, 2:4] += 0.40
        assert not elevation(expanded, path).any()
        if name == "u_wall":
            # Forward and both lateral exits are blocked; the back is open.
            points = np.array([[0., 0.], [1.4, 0.], [0., 1.2], [0., -1.2], [-1.4, 0.]])
            blocked = elevation(boxes, np.linspace(np.zeros_like(points), points, 101))
            assert blocked.max(axis=0).tolist() == [0., 0.95, 0.95, 0.95, 0.]


def test_elevation_takes_top_and_rejects_unknown_scenes():
    boxes = np.array([[0, 0, 1, 1, .2], [0, 0, .5, .5, .7]])
    np.testing.assert_allclose(elevation(boxes, [[0, 0], [.8, .8], [2, 0]]), [.7, .2, 0])
    with pytest.raises(ValueError):
        layout("typo", 0)
    with pytest.raises(ValueError):
        model_for("flat", 0, 40, -1)


def test_flat_seed_reuse_and_home_hold():
    model = model_for("flat", 0, 80, 4)
    assert model_for("flat", 17, 80, 4) is model
    assert model_for("flat", 17, 40, 0.5) is not model
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_step(model, data, nstep=1000)
    assert np.linalg.norm(data.qpos[:2]) < 0.10
    assert 0.35 < data.qpos[2] < 0.42
