"""Check the native Play path without requiring GLFW display hardware."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np
import pytest

from long_t1 import mujoco_play as sim
from long_t1.mujoco_native import _inset, native_output
from long_t1.play_mesh import STL
from long_t1.play_tof import gray_frame


def test_mesh_world_keeps_physics_and_does_not_hide_toys(tmp_path):
    for file in STL:
        (tmp_path / (file.split(".")[0] + ".obj")).write_text(
            "v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\nv 0 0 0.01\n"
            "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        )
    args = ("toy_l0_4", 2026, 400, (3.27, 0.10, 0))
    original, boxes = sim.world(*args, random_shapes=True)
    native, native_boxes = sim.world(*args, random_shapes=True, visual_path=tmp_path)
    np.testing.assert_array_equal(boxes, native_boxes)
    visible = mj.MjvOption().geomgroup[native.geom_group] > 0
    meshes = native.geom_type == mj.mjtGeom.mjGEOM_MESH
    assert meshes.sum() == 17
    np.testing.assert_array_equal(visible, (native.geom_bodyid == 0) | meshes)
    assert not native.geom_contype[meshes].any()
    assert not native.geom_conaffinity[meshes].any()
    poses = []
    for model in (original, native):
        d = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, d, 0)
        mj.mj_step(model, d, nstep=200)
        assert d.ncon > 0
        poses.append(d.qpos.copy())
    np.testing.assert_allclose(*poses, rtol=0, atol=1e-13)


def test_inset_origin_channels_and_fit():
    z = np.arange(190 * 288, dtype=np.uint8).reshape(190, 288)
    rect, img = _inset(mj.MjrRect(80, 100, 1280, 720), z)
    assert (rect.left, rect.bottom, rect.width, rect.height) == (1060, 618, 288, 190)
    assert img.shape == (190, 288, 3)
    for i in range(3):
        np.testing.assert_array_equal(img[:, :, i], z)
    small, im = _inset(mj.MjrRect(0, 0, 140, 80), z)
    assert 0 <= small.left < 140 and 0 <= small.bottom < 80
    assert im.shape == (small.height, small.width, 3)
    assert _inset(mj.MjrRect(0, 0, 0, 0), z) is None


@pytest.mark.parametrize("desktop,record", [(True, False), (True, True), (False, True)])
def test_mujoco_native_single_window_and_video(monkeypatch, desktop, record):
    from mujoco import viewer

    windows, uploads, videos, offscreen = [], [], [], []
    view = NS(
        cam=mj.MjvCamera(),
        viewport=mj.MjrRect(0, 0, 1280, 720),
        is_running=lambda: True,
        locked=False,
    )

    @contextmanager
    def lock():
        view.locked = True
        try:
            yield
        finally:
            view.locked = False

    def upload(image):
        assert not view.locked
        uploads.append(image[1])

    def sync():
        assert not view.locked

    view.lock, view.sync, view.set_images = lock, sync, upload

    @contextmanager
    def launch(m, d, **kwargs):
        assert not kwargs["show_left_ui"] and not kwargs["show_right_ui"]
        windows.append(kwargs)
        yield view

    @contextmanager
    def renderer(m, height, width):
        offscreen.append((height, width))
        yield NS(
            update_scene=lambda *a, **kw: None,
            render=lambda: np.full((height, width, 3), 101, dtype=np.uint8),
        )

    monkeypatch.setattr(viewer, "launch_passive", launch)
    monkeypatch.setattr(mj, "Renderer", renderer)
    monkeypatch.setenv("DISPLAY", ":test")
    args = NS(no_window=not desktop, uwb="off")
    data = NS(qpos=np.array([0.0, 0.0, 0.4]))
    sensor = NS(min_depth=0.25, max_depth=5.0)
    z = np.ones((190, 288), dtype=np.float32)
    z[0] = 0.5
    controller = NS(capture=0.0, camera=NS(sensor=sensor), read=lambda _: (z, 0.0))
    with native_output(None, data, args, videos.append if record else None) as present:
        assert present(controller)
        view.cam.azimuth = 103.0
        assert present(controller)
        controller.capture = 0.10
        z[-1] = 2.0
        assert present(controller)
        if desktop:
            assert view.cam.azimuth == 103.0
            windows[0]["key_callback"](ord("Q"))
            assert not present(controller)
    assert len(windows) == int(desktop)
    assert len(offscreen) == int(record)
    assert len(uploads) == (2 if desktop else 0)
    assert len(videos) == (3 if record else 0)
    gray = gray_frame(z, sensor)
    if desktop:
        np.testing.assert_array_equal(uploads[-1][..., 0], gray)
    if record:
        assert videos[-1].size == (1280, 720) and videos[-1].mode == "RGB"
        rgb = np.asarray(videos[-1])
        np.testing.assert_array_equal(rgb[12:202, 980:1268, 0], gray)
        assert (rgb[:, :980] == 101).all()
