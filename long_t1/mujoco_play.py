"""Closed-loop MuJoCo T1 playback. No Isaac Lab installation or motor interface."""

import json
import math
import time
from contextlib import ExitStack
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from .isaac.play import panel
from .isaac.task import DT
from .isaac.toy_world import TOY_BUDGET_S, toy_courses
from .isaac.world import ASSET, WHEELS, specification
from .odom_runtime import attach_odom
from .play_scores import act_with_scores
from .shadow import Shadow


def world(scene, seed, hz, goal):
    if hz <= 0 or hz % 200:
        raise ValueError(
            "Expected an integer number of physics steps per 200 Hz target"
        )
    xml = ET.parse(ASSET.with_suffix(".xml")).getroot()
    xml.find("option").set("timestep", str(1 / hz))
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth="1120", offheight="900")
    ET.SubElement(visual, "headlight", ambient=".52 .52 .52", diffuse=".72 .72 .72")
    assets = ET.SubElement(xml, "asset")
    ET.SubElement(
        assets,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        width="256",
        height="256",
        rgb1=".22 .29 .36",
        rgb2=".28 .36 .43",
    )
    ET.SubElement(
        assets,
        "material",
        name="floor",
        texture="grid",
        texrepeat="2 2",
        texuniform="true",
    )
    body = xml.find("worldbody")
    ET.SubElement(body, "light", pos="1 0 4", dir="0.2 0 -1")
    ET.SubElement(
        body, "geom", type="plane", size="0 0 .1", material="floor", name="floor"
    )
    ET.SubElement(
        body,
        "site",
        type="cylinder",
        pos=f"{goal[0]} {goal[1]} .002",
        size=".14 .001",
        rgba=".1 .96 .67 .65",
    )
    boxes = toy_courses(scene, seed)[1][0]
    boxes = boxes[boxes[:, 4] > 0]
    for i, (x, y, hx, hy, h) in enumerate(boxes):
        ET.SubElement(
            body,
            "geom",
            name=f"toy_{i}",
            type="box",
            size=f"{hx} {hy} {h / 2}",
            pos=f"{x} {y} {h / 2}",
            rgba=".99 .33 .14 1",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    return model, boxes


class Controller(Shadow):
    """Reuse the deployment sensor path, including phase, GRU and lock memory."""

    def _navigation_goal(self, goal):
        return self.nav.goal(
            self.odom,
            self.command,
            goal,
            self.sim_xy,
            self.ids if self.tick == 0 else None,
        )

    def _act(self):
        action, state, *self.prediction = act_with_scores(
            self.model, self.obs, self.state
        )
        return action, state

    def read(self, camera):
        return self.depth, self.tick * DT - self.capture

    def decide(self, d, tick):
        self.tick = tick
        pos = self.home.new_tensor(d.qpos[:3])[None]
        self.sim_xy = pos if self.nav.sensor.mode == "sim" else None
        exposure = {}
        if tick % 5 == 0:
            z, _ = self.camera._analytic_depth(
                pos, self.home.new_tensor(d.qpos[3:7])[None], self.boxes
            )
            self.depth = z[0].cpu().numpy()
            exposure = {"depth_z": z[0], "exposure": tick * DT}
        # Free-joint angular velocity is local. The third rotation row is world up in body coordinates.
        target = self.step(
            tick * DT,
            d.qvel[3:6],
            -d.body("BASELINK").xmat[6:9],
            d.qpos[self.joints],
            d.qvel[self.rates],
            d.qvel[self.wheels],
            **exposure,
        )
        return target.cpu().numpy()


def advance(model, d, target):
    """Four position setpoints per 20 ms policy tick."""
    start = d.ctrl.copy()
    steps = round(0.005 / model.opt.timestep)
    for k in range(1, 5):
        d.ctrl[:] = start + (target - start) * (k / 4)
        mj.mj_step(model, d, nstep=steps)
    mj.mj_forward(model, d)


def camera_setup(cam):
    cam.distance = 2.15
    cam.azimuth = 118
    cam.elevation = -27


def compose(renderer, cam, d, controller, title, episode, a, supervised):
    cam.lookat[:] = d.qpos[:3] + [0.34, 0, -0.12]

    hud = panel(
        controller,
        controller.obs,
        controller,
        controller.nav,
        controller.prediction,
        title,
        episode,
        a.scene,
        supervised,
        "" if a.no_window else "Q quit",
    )
    if renderer is None:
        return hud
    renderer.update_scene(d, camera=cam)
    image = Image.new("RGB", (1920, 900), "#091725")
    image.paste(Image.fromarray(renderer.render()))
    image.paste(hud.resize((800, 500), Image.Resampling.LANCZOS), (1120, 200))
    from .play_view import _font

    draw = ImageDraw.Draw(image)
    draw.text((1160, 68), "MUJOCO   /   T1", font=_font(34, True), fill="#53ead0")
    draw.text(
        (1160, 130),
        f"{round(1 / d.model.opt.timestep)} Hz physics    /    50 Hz policy    /    10 Hz ToF",
        font=_font(22, False),
    )
    draw.text(
        (1160, 740),
        f"Time   {d.time:.2f} s      /      Base height   {d.qpos[2]:.3f} m",
        font=_font(22, False),
    )
    draw.text(
        (1160, 794),
        "Clean dynamics   /   Geometric depth   /   Closed loop",
        font=_font(19, False),
        fill="#a6c2da",
    )
    return image


@torch.no_grad()
def simulate(actor, data, a, nav, show, supervised):
    cfg = data["config"]
    rng = np.random.default_rng(a.seed)
    title = (
        cfg.get("placement", {}).get("method", "PFF15" if "pff" in cfg else "LoNG")
        + f" #{data['iteration']}"
    )
    if data["iteration"] == 0:
        title = "UNTRAINED / " + title
    for ep in range(1, a.episodes + 1):
        x, radius = {
            "toy_empty_walk": (rng.uniform(0.65, 1.05), 0.04),
            "toy_empty_brake": (rng.uniform(0.85, 1.85), 0.12),
        }.get(a.scene, (3.27, math.atan2(0.4, 3.27)))
        yaw = rng.uniform(-radius, radius)
        goal = (x, x * math.tan(yaw), yaw)
        m, boxes = world(
            a.scene, cfg["isaac"]["layout_seed"], cfg["isaac"]["physics_hz"], goal
        )
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_forward(m, d)
        c = Controller(cfg, actor, goal)
        attach_odom(c.odom, data, gain=a.odom_gain)
        c.nav = nav
        c.boxes = c.home.new_tensor(boxes)[None]
        c.goals = c.command
        names = specification()[0]
        c.joints = [m.joint(n).qposadr[0] for n in names]
        c.rates = [m.joint(n).dofadr[0] for n in names]
        c.wheels = [m.joint(n).dofadr[0] for n in WHEELS]
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        camera_setup(cam)
        reason = "time_limit"
        with ExitStack() as stack:
            viewer = None
            if not a.no_window:
                from mujoco.viewer import launch_passive

                viewer = stack.enter_context(
                    launch_passive(m, d, show_left_ui=False, show_right_ui=False)
                )
                with viewer.lock():
                    camera_setup(viewer.cam)
            renderer = (
                stack.enter_context(mj.Renderer(m, height=900, width=1120))
                if a.video
                else None
            )
            deadline = time.perf_counter()
            for tick in range(round(TOY_BUDGET_S[a.scene] / DT)):
                if d.qpos[2] < 0.16 or d.body("BASELINK").xmat[8] < 0.45:
                    reason = "fall"
                    break
                target = c.decide(d, tick)
                if viewer:
                    if not viewer.is_running():
                        return
                    with viewer.lock():
                        viewer.cam.lookat[:] = d.qpos[:3] + [0.34, 0, -0.12]
                    viewer.sync()
                if tick % (50 // a.fps) == 0 and not show(
                    compose(renderer, cam, d, c, title, ep, a, supervised)
                ):
                    return
                advance(m, d, target)
                if viewer or a.uwb == "stream":
                    deadline += DT / a.speed
                    time.sleep(max(0, deadline - time.perf_counter()))
                    deadline = max(deadline, time.perf_counter() - 0.1)
        print(
            json.dumps(
                {
                    "backend": "mujoco",
                    "episode": ep,
                    "duration_s": round(d.time, 4),
                    "reason": reason,
                    "distance_m": float(np.linalg.norm(d.qpos[:2] - goal[:2])),
                }
            ),
            flush=True,
        )
