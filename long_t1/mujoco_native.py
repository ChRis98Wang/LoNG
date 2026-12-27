"""MuJoCo passive viewer with a single, unlabelled head-depth inset."""

import copy
import os
import sys
import time
from contextlib import ExitStack, contextmanager

import mujoco as mj
import numpy as np
from PIL import Image

from .play_tof import gray_frame


def _inset(viewport, gray):
    """Fit the 288 x 190 image to a small window and use OpenGL's bottom origin."""
    w, h = viewport.width, viewport.height
    if min(w, h) <= 0:
        return None
    margin = min(12, w // 12, h // 12)
    scale = min(1.0, (w - 2 * margin) / 288, (h - 2 * margin) / 190)
    width, height = max(1, int(288 * scale)), max(1, int(190 * scale))
    if (width, height) != (288, 190):
        gray = np.asarray(
            Image.fromarray(gray).resize((width, height), Image.Resampling.NEAREST)
        )
    rect = mj.MjrRect(
        viewport.left + w - width - margin,
        viewport.bottom + h - height - margin,
        width,
        height,
    )
    # Handle.set_images accepts ordinary top-to-bottom RGB and flips it internally.
    return rect, np.repeat(gray[..., None], 3, axis=2)


def _camera(cam, data):
    cam.lookat[:] = data.qpos[:3] + [0.39, 0, -0.14]
    cam.distance = 1.75
    cam.azimuth = 62
    cam.elevation = -26


@contextmanager
def native_output(model, data, args, show):
    """Use the actual simulation model. Offscreen rendering is only for MP4."""
    paused = quit_requested = False

    def key(code):
        nonlocal paused, quit_requested
        if code in (ord("Q"), ord("q"), 256):
            quit_requested = True
        elif code == 32 and args.uwb != "stream":
            paused = not paused

    with ExitStack() as stack:
        viewer = None
        if not args.no_window:
            if sys.platform.startswith("linux") and not (
                os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
            ):
                raise RuntimeError("No display. Use --no-window --video result.mp4")
            from mujoco.viewer import launch_passive

            viewer = stack.enter_context(
                launch_passive(
                    model,
                    data,
                    show_left_ui=False,
                    show_right_ui=False,
                    key_callback=key,
                )
            )
            with viewer.lock():
                _camera(viewer.cam, data)
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        _camera(camera, data)
        renderer = None
        if show is not None:
            renderer = stack.enter_context(mj.Renderer(model, height=720, width=1280))
        previous = data.qpos[:2].copy()
        exposure = gray = last_inset = None

        def present(controller):
            nonlocal exposure, gray, last_inset, camera
            if gray is None or exposure != controller.capture:
                depth, _ = controller.read(controller.camera)
                gray = gray_frame(depth, controller.camera.sensor)
                exposure = controller.capture
                last_inset = None

            shift = data.qpos[:2] - previous
            previous[:] = data.qpos[:2]
            if viewer is not None:
                while True:
                    if quit_requested or not viewer.is_running():
                        return False
                    with viewer.lock():
                        # Keep the follower offset, azimuth and zoom chosen by the user.
                        viewer.cam.lookat[:2] += shift
                        shift[:] = 0
                        camera = copy.copy(viewer.cam)
                        viewport = viewer.viewport
                    if viewport is not None:
                        area = (
                            viewport.left,
                            viewport.bottom,
                            viewport.width,
                            viewport.height,
                        )
                        if area != last_inset:
                            image = _inset(viewport, gray)
                            if image is not None:
                                viewer.set_images(image)
                                last_inset = area
                    # Image delivery and sync acquire viewer resources internally.
                    viewer.sync()
                    if not paused:
                        break
                    time.sleep(0.025)
            else:
                camera.lookat[:2] += shift
            if renderer is not None:
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                frame.paste(Image.fromarray(gray), (1280 - 288 - 12, 12))
                return show(frame) is not False
            return True

        yield present
