"""Native Isaac Lab Play contracts. No display, driver, assets or weights required."""

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from long_t1.isaac import play, play_native, toy_register
from long_t1.play_sensors import DeliveredDepth
from long_t1.play_tof import gray_frame


def test_default_play_keeps_isaac_viewer(monkeypatch):
    args = play.parse(["--checkpoint", "demo.pt"])
    assert args.native and args.backend == "isaaclab"
    events = []
    cfg = NS(sim=NS(device="cuda:0"))
    monkeypatch.setattr(toy_register, "make_toy_env_cfg", lambda *_: cfg)

    @contextmanager
    def visuals(conf, cli):
        assert conf is cfg and cli is args
        events.append("visuals")
        yield
        events.append("cleanup")

    def launch(*, cfg, launcher_args):
        events.append(launcher_args["visualizer"])
        return nullcontext()

    def make(name, cfg):
        assert name == "LoNG-Toy-T1-v0"
        return NS(unwrapped=cfg, close=lambda: events.append("close"))

    monkeypatch.setattr(play_native, "native_scene", visuals)
    monkeypatch.setitem(sys.modules, "gymnasium", NS(make=make))
    monkeypatch.setitem(sys.modules, "isaaclab.app", NS(launch_simulation=launch))
    monkeypatch.setitem(sys.modules, "cv2", None)
    with (
        toy_register.launch_toy({}, 1, native_play=args) as env,
        play.output(args) as writer,
    ):
        assert env is cfg and writer is None and args.view is None
    assert events == ["visuals", "newton", "close", "cleanup"]


def test_z_limits_are_fixed_and_invalid_is_black():
    z = np.full((190, 288), np.nan, np.float32)
    z[0, :8] = [0, 0.24, 0.25, 1, 6, 6.01, np.inf, -1]
    sensor = NS(min_depth=0.25, max_depth=6.0)
    image = gray_frame(z, sensor)
    assert image.shape == (190, 288) and image.dtype == np.uint8
    assert image[0, :8].tolist() == [0, 0, 255, 224, 16, 0, 0, 0]
    assert not gray_frame(None, sensor).any()
    with pytest.raises(ValueError, match="288x190"):
        gray_frame(z.T, sensor)


@pytest.mark.parametrize("offscreen", [False, True])
def test_only_delivered_exposure_is_shown(offscreen):
    from collections import namedtuple

    class Vec3(namedtuple("Vec", "x y z")):
        def __add__(self, v):
            return Vec3(self.x + v.x, self.y + v.y, self.z + v.z)

    images, poses, overlays = [], [], []
    viewer = NS(
        log_image=lambda name, im: images.append((name, im)),
        camera=NS(pos=Vec3(0, 0, 1)),
    )
    viz = NS(
        cfg=NS(backend=NS(visualizer_type="newton")),
        _viewer=viewer,
        is_running=lambda: True,
        set_camera_view=lambda eye, target: poses.append((eye, target)),
        register_ui_callback=lambda cb, position: overlays.append(position),
        render_rgb_array=lambda: np.zeros((720, 1280, 3), np.uint8),
    )
    native = play_native.NativePlay(NS(sim=NS(visualizers=[viz])), offscreen)
    camera = NS(
        sensor=NS(max_age=0.3, min_depth=0.25, max_depth=6),
        max_lag=6,
        _now=0.1,
        actor=NS(stamp=[-np.inf]),
    )
    tap = DeliveredDepth(camera)
    tap.capture(5, torch.ones(1, 190, 288))
    root = torch.tensor([[0.0, 16.0, 0.4]])
    task = NS(camera=camera, _robot=NS(data=NS(root_link_pose_w=NS(torch=root))))
    assert native.update(task, tap)
    assert not native.pixels.any()
    assert poses[0][1][1] == 16
    camera.actor.stamp[0] = 0.1
    camera._now = 0.16
    root[0, 0] += 0.25
    native.update(task, tap)
    assert viewer.camera.pos == Vec3(0.25, 0, 1)
    assert native.pixels[0, 0] == 224
    camera._now = 0.2
    tap.capture(10, torch.full((1, 190, 288), 6.0))
    native.update(task, tap)
    movie = np.asarray(native.movie_frame())
    assert movie.shape == (720, 1280, 3)
    assert (movie[12:202, 980:1268] == 224).all()
    assert not movie[:, :980].any()
    camera._now = 0.42
    native.update(task, tap)
    assert not native.pixels.any()
    if offscreen:
        assert images == overlays == []
    else:
        assert overlays == ["free"]
        assert [name for name, _ in images] == ["ToF"] * 3
        viz.is_running = lambda: False
        assert not native.update(task, tap)
