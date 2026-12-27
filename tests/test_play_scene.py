"""A genuine T1 FK fixture, plus missing telemetry and unexpected link names."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from long_t1.play_scene import _articulation, _links, compose_scene
from long_t1.play_view import render_frame


def test_missing_base_or_unknown_links_keep_the_actor_dashboard():
    frame = render_frame()
    for names, poses in (
        ([], []),
        (["other"], [[1, 2, 3, 0, 0, 0, 1]]),
        (["BASELINK"], np.zeros((1, 7))),
    ):
        out = compose_scene(frame, names, poses, None, None)
        assert out.size == (1920, 900)
        assert np.array_equal(np.asarray(out)[:, :1440], frame)


def test_simulator_t1_motion_goal_and_toy_overlays():
    mj = pytest.importorskip("mujoco")
    path = Path(__file__).parents[1] / "long_t1/assets/t1.xml"
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    names = [model.body(i).name for i in range(1, model.nbody)]

    def links():
        mj.mj_forward(model, data)
        return np.column_stack((data.xpos[1:], data.xquat[1:, [1, 2, 3, 0]]))

    home = links()
    for leg, parts in _articulation(_links(names, home)).items():
        np.testing.assert_allclose(parts[4], data.site("sole_" + leg).xpos, atol=1e-8)
    frame = render_frame()

    def side(poses, boxes=(), goal=None):
        out = compose_scene(frame, names, poses, boxes, goal)
        return np.asarray(out)[:, 1440:]

    initial = side(home)
    np.testing.assert_array_equal(initial, side(home, np.zeros((96, 5))))
    assert not np.array_equal(initial, side(home, [[0.34, 0.1, 0.04, 0.05, 0.06]]))
    assert not np.array_equal(initial, side(home, goal=[3.27, 0.15, 0]))
    data.qpos[8] += 0.4
    data.qpos[16] += 0.6
    assert not np.array_equal(initial, side(links()))
