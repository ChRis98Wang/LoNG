"""Isaac Lab 3.1 Play. Keep the Manager's own Newton viewer and sensor clock."""

import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..play_tof import gray_frame


@contextmanager
def native_scene(cfg, args):
    """Keep the temporary visual layer available until the Manager closes."""
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg

    from ..play_mesh import mesh_source
    from .play_visual import build_visual_usd
    from .world import ASSET

    with TemporaryDirectory(prefix="long-play-") as folder:
        path = build_visual_usd(
            ASSET, mesh_source(args.mesh_source), Path(folder) / "t1.usdc"
        )
        cfg.scene.robot.spawn.usd_path = str(path)
        cfg.sim.visualizer_cfgs = [
            VisualizerCfg(
                backend=NewtonGLBackendCfg(show_collision=False, rtx_camera=False),
                headless=args.no_window,
                window=WindowCfg(size=(1280, 720), fps=50),
                enable_live_plots=False,
                enable_markers=False,
            )
        ]
        yield


class NativePlay:
    """Only the active lane and the delivered head ToF. Never creates a second window."""

    def __init__(self, env, no_window):
        self.viz = next(
            (
                v
                for v in env.sim.visualizers
                if v.cfg.backend.visualizer_type == "newton"
            ),
            None,
        )
        if self.viz is None:
            raise RuntimeError("Isaac Lab Play requires the Newton GL visualizer")
        # Isaac Lab 3.1 exposes the UI callback on the visualizer and log_image
        # on the underlying Newton ViewerGL. Keep this adapter local to Play.
        self.viewer = self.viz._viewer
        self.no_window = no_window
        self.previous = self.pixels = self.stamp = None
        self.placed = False
        if not no_window:
            # Newton 1.9's legacy UI unconditionally draws its performance
            # overlay in the same corner. Suppress it on this window only.
            gui = getattr(self.viewer, "gui", None)
            if gui is not None:
                gui._render_stats_overlay = lambda **kwargs: None
            self.viz.register_ui_callback(self._arrange, position="free")

    def _arrange(self, imgui):
        if self.placed or self.pixels is None:
            return
        import newton

        # The free callback runs after Newton creates its native image window.
        # Position once only, so normal dragging, resizing and reopening work.
        width = imgui.get_main_viewport().work_size.x
        imgui.set_window_collapsed(f"Newton Viewer v{newton.__version__}", True)
        imgui.set_window_size("ToF", imgui.ImVec2(304, 230))
        imgui.set_window_pos("ToF", imgui.ImVec2(max(0, width - 316), 12))
        self.placed = True

    def update(self, task, tap):
        if not self.no_window and not self.viz.is_running():
            return False
        x, y = task._robot.data.root_link_pose_w.torch[0, :2].tolist()
        if self.previous is None:
            self.viz.set_camera_view((x - 0.8, y - 1.6, 1.05), (x + 0.4, y, 0.24))
        else:
            # Translate with the base without overwriting user yaw, pitch or zoom.
            camera = self.viewer.camera
            dx, dy = x - self.previous[0], y - self.previous[1]
            camera.pos += type(camera.pos)(dx, dy, 0.0)
        self.previous = x, y
        camera = task.camera
        stamp = float(camera.actor.stamp[0])
        if (
            not math.isfinite(stamp)
            or not 0 <= float(camera._now) - stamp <= camera.sensor.max_age
        ):
            stamp = None
        if self.pixels is None or stamp != self.stamp:
            self.stamp = stamp
            self.pixels = gray_frame(tap.read(camera)[0], camera.sensor)
            if not self.no_window:
                self.viewer.log_image("ToF", self.pixels)
        return True

    def movie_frame(self):
        """Native RGB capture omits ImGui. Insert the same depth once for MP4."""
        from PIL import Image, ImageOps

        image = Image.fromarray(self.viz.render_rgb_array()).convert("RGB")
        if image.size != (1280, 720):
            image = ImageOps.pad(image, (1280, 720))
        image.paste(Image.fromarray(self.pixels), (980, 12))
        return image
