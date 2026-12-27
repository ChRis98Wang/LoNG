"""UI, sensor and renderer contracts without network or display dependencies."""

import io
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from PIL import Image

from long_t1 import play_mesh
from long_t1.isaac import play, toy_train
from long_t1.isaac.frames import HeadToF
from long_t1.isaac.toy_shapes import fixed_parts
from long_t1.play_dashboard import EDGE, depth_image


def test_tof_depth_contrast_only_uses_valid_sensor_data():
    z = np.full((190, 288), 1.0, dtype=np.float32)
    z[:12, :] = np.inf
    z[12:24] = 0.0
    z[25:28] = 5.1
    z[50:62, 40:64] = 0.93
    saved = z.copy()
    raw, ratio, near = depth_image(z, 0.25, 5.0, False)
    overlay, *_ = depth_image(z, 0.25, 5.0, True)
    assert ratio == pytest.approx((190 - 27) / 190) and near == pytest.approx(0.93)
    assert overlay.getpixel((40, 50)) == EDGE
    assert raw.getpixel((40, 50)) != EDGE
    assert raw.getpixel((43, 26)) == raw.getpixel((43, 16)) == raw.getpixel((43, 0))
    assert overlay.getpixel((50, 55)) == raw.getpixel((50, 55))
    np.testing.assert_array_equal(z, saved)
    assert depth_image(np.zeros_like(z), 0.25, 5.0, True) == (None, 0, None)


def test_l0_at_entry_and_after_toys_leave_the_head_view():
    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(Path(__file__).parents[1] / "configs/toy_isaac.yaml")
    )
    cam = HeadToF(cfg, 1, "cpu", False)
    boxes = torch.from_numpy(fixed_parts("toy_l0_4", 2026, 0)[:8])[None]
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    def read(x, scene):
        z, _ = cam._analytic_depth(torch.tensor([[x, 0.0, 0.4]]), q, scene)
        raw = z[0].numpy()
        pic, *_ = depth_image(raw, cam.sensor.min_depth, cam.sensor.max_depth, True)
        return raw, (np.asarray(pic) == EDGE).all(-1)

    empty, no_edges = read(0.0, boxes[:, :0])
    z, edges = read(0.0, boxes)
    assert not no_edges.any()
    assert edges.sum() > 50 and (z[edges] < empty[edges]).all()
    # A simulator overview still contains these toys, but they must disappear
    # from the depth view once passed. No labels or stale outlines.
    after, end_edges = read(3.0, boxes)
    np.testing.assert_allclose(after, empty)
    assert not end_edges.any()


def test_original_mesh_download_is_verified_cached_and_atomic(tmp_path, monkeypatch):
    payload = b"unit test STL"
    name = "base.STL"
    monkeypatch.setitem(play_mesh.STL, name, play_mesh._blob(payload))
    monkeypatch.setattr(play_mesh, "urlopen", lambda *a, **kw: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="Unexpected contents"):
        play_mesh._fetch(tmp_path, name)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(play_mesh, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    play_mesh._fetch(tmp_path, name)
    monkeypatch.setattr(
        play_mesh, "urlopen", lambda *a, **kw: pytest.fail("cache miss")
    )
    play_mesh._fetch(tmp_path, name)
    assert (tmp_path / name).read_bytes() == payload
    monkeypatch.setenv("T1_MESHDIR", str(tmp_path))
    assert play_mesh.mesh_source() == tmp_path
    assert play_mesh.mesh_source(tmp_path / name) == tmp_path / name


def test_one_desktop_surface_controls_and_teardown(monkeypatch):
    windows, shown, closed = [], [], []
    keys = iter((ord("d"), ord("r"), 32, 32, ord("q")))
    cv = NS(
        WINDOW_NORMAL=0,
        WINDOW_GUI_NORMAL=16,
        WND_PROP_VISIBLE=4,
        FONT_HERSHEY_SIMPLEX=0,
        EVENT_LBUTTONDOWN=1,
        EVENT_LBUTTONUP=4,
        EVENT_MOUSEMOVE=0,
        EVENT_MOUSEWHEEL=10,
        namedWindow=lambda name, _: windows.append(name),
        setMouseCallback=lambda *a: None,
        resizeWindow=lambda *a: None,
        imshow=lambda name, img: shown.append((name, img.shape)),
        putText=lambda *a: None,
        waitKey=lambda _: next(keys),
        getWindowProperty=lambda *a: 1,
        destroyWindow=closed.append,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv)
    monkeypatch.setenv("DISPLAY", ":test")
    a = play.parse(["--dashboard", "--backend", "mujoco", "--checkpoint", "unneeded.pt"])
    im = Image.new("RGB", (1920, 900))
    with play.output(a) as show:
        assert show(im) and a.raw_tof
        cam = a.view.camera
        a.view.mouse(cv, 0, 1584, 202, 0, None)
        assert a.view.pixel == (140, 40)
        start = cam.azimuth
        a.view.mouse(cv, 1, 120, 120, 0, None)
        a.view.mouse(cv, 0, 150, 130, 0, None)
        assert cam.azimuth != start
        assert show(im) and cam.azimuth == start
        assert show(im)
        assert not show(im)
    assert len(windows) == 1 and windows == closed
    assert all(name == windows[0] and size == (900, 1920, 3) for name, size in shown)


def test_isaac_legacy_dashboard_disables_the_simulator_viewer(monkeypatch):
    from contextlib import nullcontext

    from long_t1.isaac import toy_register

    seen = []
    cfg = NS(sim=NS(device="cpu"))
    monkeypatch.setattr(toy_register, "make_toy_env_cfg", lambda *_: cfg)
    monkeypatch.setitem(
        sys.modules,
        "gymnasium",
        NS(make=lambda *a, **kw: NS(unwrapped=cfg, close=lambda: None)),
    )

    def launch_simulation(*, cfg, launcher_args):
        seen.append(launcher_args)
        return nullcontext()

    monkeypatch.setitem(
        sys.modules, "isaaclab.app", NS(launch_simulation=launch_simulation)
    )
    for settings in ({}, {"isaac": {"play_single_window": True}}):
        with toy_register.launch_toy(settings, 1) as env:
            assert env is cfg
    assert "visualizer" not in seen[0]
    assert seen[1]["visualizer"] == "none"
