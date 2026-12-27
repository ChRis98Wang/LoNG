"""Closed-loop MuJoCo T1 playback. No Isaac Lab installation or motor interface."""

import json
import math
import time
from contextlib import nullcontext
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from .isaac.play import controls, panel
from .isaac.task import DT
from .isaac.toy_world import TOY_BUDGET_S, toy_courses
from .isaac.world import ASSET, WHEELS, specification
from .mujoco_audit import ContactAudit
from .odom_runtime import attach_odom
from .play_scores import act_with_scores
from .shadow import Shadow


def world(scene, seed, hz, goal, *, random_shapes=False, variant=0, visual_path=None):
    """Return the physics model and the identical unpadded box list for ToF."""
    if hz <= 0 or hz % 200:
        raise ValueError(
            "Expected an integer number of physics steps per 200 Hz target"
        )
    xml = ET.parse(ASSET.with_suffix(".xml")).getroot()
    xml.find("option").set("timestep", str(1 / hz))
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="900")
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
    if visual_path is not None:
        from .play_urdf import attach_urdf

        # MuJoCo hides group 3 by default. Keep all contact shapes in physics.
        for geom in body.findall("body//geom"):
            geom.set("group", "3")
        attach_urdf(xml, visual_path)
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
    if random_shapes:
        from .isaac.toy_shapes import fixed_parts

        boxes = fixed_parts(scene, seed, variant)
    else:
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
            self.model, self.obs, self.state, self.audit.trace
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


def advance(model, d, target, audit=None):
    """Four position setpoints per 20 ms policy tick."""
    if audit is not None:
        audit.start_interval()
    start = d.ctrl.copy()
    steps = round(0.005 / model.opt.timestep)
    for k in range(1, 5):
        d.ctrl[:] = start + (target - start) * (k / 4)
        if audit is None:
            mj.mj_step(model, d, nstep=steps)
        else:
            for _ in range(steps):
                mj.mj_step(model, d)
                audit.substep(model, d)
    mj.mj_forward(model, d)


def compose(renderer, names, d, controller, title, episode, a, supervised):
    audit = controller.audit
    poses = np.column_stack((d.xpos, d.xquat[:, [1, 2, 3, 0]]))
    view = (
        renderer.render(
            names, poses, audit.boxes, audit.goal, audit.parts_per_toy, audit.touched
        )
        if renderer
        else None
    )
    layout = f"Seed {controller.cfg['isaac']['layout_seed']}"
    if controller.layout_variant is not None:
        layout += f"   /   Variant {controller.layout_variant}"
    return panel(
        controller,
        controller.obs,
        controller,
        controller.nav,
        controller.prediction,
        title,
        episode,
        a.scene,
        supervised,
        controls(a),
        view=view,
        course=audit.course(d, (660, 252)),
        backend="MuJoCo",
        layout=layout,
        contrast=not a.raw_tof,
        stats=audit.summary(),
        pixel=getattr(renderer, "pixel", None),
    )


@torch.no_grad()
def simulate(actor, data, a, nav, show, supervised):
    cfg = data["config"]
    rng = np.random.default_rng(a.seed)
    seed = cfg["isaac"]["layout_seed"]
    random_shapes = getattr(a, "random_shapes", None)
    if random_shapes is None:
        random_shapes = cfg["toy"]["scene"].get("random_shapes", False)
    pinned = getattr(a, "layout_variant", None)
    title = (
        cfg.get("placement", {}).get("method", "PFF15" if "pff" in cfg else "LoNG")
        + f" #{data['iteration']}"
    )
    if getattr(getattr(actor, "risk_field", None), "enabled", False):
        title = "LoNG Risk #" + str(data["iteration"])
    if cfg.get("foothold_control", "free") != "free":
        title += f"  /  {cfg['foothold_control']}"
    if data["iteration"] == 0:
        title = "UNTRAINED / " + title
    native = getattr(a, "native", False)
    visual_path = None
    if native:
        from .mujoco_native import native_output
        from .play_mesh import mesh_source

        visual_path = mesh_source(a.mesh_source)
    for ep in range(1, a.episodes + 1):
        x, radius = {
            "toy_empty_walk": (rng.uniform(0.65, 1.05), 0.04),
            "toy_empty_brake": (rng.uniform(0.85, 1.85), 0.12),
        }.get(a.scene, (3.27, math.atan2(0.4, 3.27)))
        yaw = rng.uniform(-radius, radius)
        goal = (x, x * math.tan(yaw), yaw)
        variant = ep - 1 if pinned is None else pinned
        m, boxes = world(
            a.scene,
            seed,
            cfg["isaac"]["physics_hz"],
            goal,
            random_shapes=random_shapes,
            variant=variant,
            visual_path=visual_path,
        )
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_forward(m, d)
        c = Controller(cfg, actor, goal)
        attach_odom(c.odom, data, gain=a.odom_gain)
        c.nav = nav
        c.layout_variant = variant if random_shapes else None
        c.audit = ContactAudit(
            m, boxes, goal, c.device, parts_per_toy=2 if random_shapes else 1
        )
        if random_shapes:
            print(
                f"Episode {ep} | Layout seed {seed} | Variant {variant} | {c.audit.toy_count} toys",
                flush=True,
            )
        c.saved_scene = getattr(a, "saved_scene", "unknown")
        c.boxes = c.home.new_tensor(boxes)[None]
        c.goals = c.command
        names = specification()[0]
        c.joints = [m.joint(n).qposadr[0] for n in names]
        c.rates = [m.joint(n).dofadr[0] for n in names]
        c.wheels = [m.joint(n).dofadr[0] for n in WHEELS]
        body_names = [m.body(i).name for i in range(m.nbody)]
        reason = "time_limit"
        output = native_output(m, d, a, show) if native else nullcontext()
        with output as present:
            deadline = time.perf_counter()
            for tick in range(round(TOY_BUDGET_S[a.scene] / DT)):
                if d.qpos[2] < 0.16 or d.body("BASELINK").xmat[8] < 0.45:
                    reason = "fall"
                    break
                target = c.decide(d, tick)
                c.audit.command(d, target)
                if tick % (50 // a.fps) == 0:
                    if present is not None:
                        if not present(c):
                            return
                    elif not show(
                        compose(
                            getattr(a, "view", None),
                            body_names,
                            d,
                            c,
                            title,
                            ep,
                            a,
                            supervised,
                        )
                    ):
                        return
                advance(m, d, target, c.audit)
                c.audit.finish(d, c.moving)
                if not a.no_window or a.uwb == "stream":
                    deadline += DT / a.speed
                    time.sleep(max(0, deadline - time.perf_counter()))
                    deadline = max(deadline, time.perf_counter() - 0.1)
        print(
            json.dumps(
                {
                    "backend": "mujoco",
                    "checkpoint_scene": c.saved_scene,
                    "play_scene": a.scene,
                    "layout_seed": seed,
                    "layout_variant": c.layout_variant,
                    "random_shapes": random_shapes,
                    **c.audit.summary(),
                    "episode": ep,
                    "duration_s": round(d.time, 4),
                    "reason": reason,
                    "distance_m": float(np.linalg.norm(d.qpos[:2] - goal[:2])),
                }
            ),
            flush=True,
        )
