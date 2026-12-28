"""Native Isaac Lab 3.1 playback with one head ToF inset.

python -m long_t1.isaac.play --checkpoint runs/example/latest.pt --scene toy_l0_4
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ..odom_runtime import attach_odom
from ..play_scores import act_with_scores
from ..play_sensors import DeliveredDepth, PlayNavigation, StreamReader
from ..run import make_model, setup, upgrade_tof
from ..uwb import UWB
from .evaluate import EVAL_SCENES, evaluation_ticks
from .task import DT
from .toy_register import launch_toy
from .toy_world import ALL_TOY_SCENES, TOY_COUNTS


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--backend", choices=("isaaclab", "mujoco"), default="isaaclab")
    p.add_argument("--device")
    p.add_argument(
        "--dashboard",
        dest="native",
        action="store_false",
        help="Opt into the legacy OpenCV diagnostics instead of the native viewer.",
    )
    meshes = p.add_mutually_exclusive_group()
    meshes.add_argument(
        "--mesh-dir",
        type=Path,
        dest="mesh_source",
        help="Local T1-V2 visual meshes. Defaults to T1_MESHDIR, nearby assets or verified cache.",
    )
    meshes.add_argument(
        "--visual-urdf",
        type=Path,
        dest="mesh_source",
        help="Local T1-V2 URDF referencing its visual meshes.",
    )
    p.add_argument(
        "--raw-tof",
        action="store_true",
        help="Disable the edge overlay in --dashboard. Native playback always uses grayscale.",
    )
    p.add_argument("--seed", type=int, default=3029)
    p.add_argument("--layout-seed", type=int)
    p.add_argument(
        "--scene", choices=EVAL_SCENES, help="Defaults to the checkpoint lane"
    )
    p.add_argument("--dr-mode", choices=("clean", "checkpoint", "full"))
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument(
        "--odom-gain",
        type=float,
        help="Override GRU gain. 0 selects analytic odometry.",
    )
    p.add_argument("--uwb", choices=("off", "sim", "csv", "stream"), default="off")
    p.add_argument("--uwb-csv", type=Path)
    p.add_argument(
        "--uwb-origin", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y")
    )
    p.add_argument("--uwb-yaw-deg", type=float, default=0.0)
    p.add_argument(
        "--uwb-gain",
        type=float,
        default=0.0,
        help="0 displays only. Positive gain corrects goal translation.",
    )
    p.add_argument("--uwb-noise-m", type=float, default=0.03)
    p.add_argument("--uwb-latency-s", type=float, default=0.10)
    p.add_argument("--uwb-max-age-s", type=float, default=0.35)
    p.add_argument("--uwb-min-quality", type=float, default=0.5)
    p.add_argument(
        "--video", type=Path, help="New MP4 file. Requires ffmpeg with libx264."
    )
    p.add_argument(
        "--no-window", action="store_true", help="Write video without a desktop window"
    )
    p.add_argument("--fps", type=int, choices=(10, 25, 50), default=25)
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Preview speed. Recorded time stays physical.",
    )
    p.add_argument(
        "--spatial-ttl-s",
        type=float,
        help="Spatial memory lifetime override for this replay only",
    )
    p.add_argument(
        "--random-shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use compound toy layouts. Default follows the training configuration.",
    )
    p.add_argument(
        "--layout-variant",
        type=int,
        help="Reproduce an unshifted random shape layout on either backend",
    )
    a = p.parse_args(argv)
    if a.layout_variant is not None:
        if a.layout_variant < 0 or a.random_shapes is False:
            p.error("--layout-variant needs random shapes and a nonnegative integer")
        a.random_shapes = True
    if a.backend == "mujoco":
        if a.dr_mode not in (None, "clean"):
            p.error("MuJoCo only supports --dr-mode clean")
        a.dr_mode = "clean"
        a.device = a.device or "cpu"
    else:
        a.device = a.device or "cuda:0"
        a.dr_mode = a.dr_mode or "checkpoint"
    if a.episodes < 1 or not math.isfinite(a.speed) or a.speed <= 0:
        p.error("Positive episodes and speed required")
    if a.no_window and not a.video:
        p.error("--no-window requires --video")
    if a.odom_gain is not None and not 0 <= a.odom_gain <= 1:
        p.error("Expected --odom-gain in [0,1]")
    if a.uwb == "off" and a.uwb_gain:
        p.error("Select a UWB source for fusion")
    if a.uwb in ("csv", "stream") and a.episodes != 1:
        p.error("Use one synchronized episode per external UWB source")
    if a.uwb == "stream" and a.speed != 1:
        p.error("Use real time with a live stream")
    if a.video and (a.video.suffix.lower() != ".mp4" or a.video.exists()):
        p.error("Choose a new .mp4 path")
    return a


def checkpoint_scene(data):
    scene = data["config"]["toy"]["scene"]["name"]
    if scene == "curriculum":
        level = data.get("curriculum", {}).get("level")
        if not isinstance(level, int) or not 0 <= level < len(ALL_TOY_SCENES):
            raise ValueError("Missing saved course level. Pass --scene explicitly.")
        return ALL_TOY_SCENES[level]
    if scene not in EVAL_SCENES:
        raise ValueError("Unknown saved course")
    return scene


def supervision_hint(data):
    # Current evaluation scene does not establish the source of the weights.
    cfg = data["config"]
    name = cfg["toy"]["scene"]["name"]
    if name in ALL_TOY_SCENES[len(TOY_COUNTS) :]:
        return False
    if cfg["toy"]["curriculum"].get("staged") and name == "curriculum":
        level = data.get("curriculum", {}).get("level")
        if isinstance(level, int) and level >= len(TOY_COUNTS):
            return False
    return None


def navigation(a):
    sensor = UWB(
        a.uwb,
        csv_path=a.uwb_csv,
        gain=a.uwb_gain,
        noise_m=a.uwb_noise_m,
        latency_s=a.uwb_latency_s,
        max_age_s=a.uwb_max_age_s,
        min_quality=a.uwb_min_quality,
        origin_xy=a.uwb_origin,
        yaw_deg=a.uwb_yaw_deg,
        seed=a.seed,
    )
    return PlayNavigation(
        sensor, StreamReader(sys.stdin.fileno()) if a.uwb == "stream" else None
    )


@contextmanager
def output(a):
    """Write each presented frame once. Pausing does not duplicate video frames."""
    size = (1280, 720) if a.native else (1920, 900)
    a.view = None
    if not a.native:
        from ..play_mesh import MeshView

        a.view = MeshView(a.mesh_source)
    cv = writer = None
    opened = False
    name = "LoNG T1 | Play"
    if not a.native and not a.no_window:
        if sys.platform.startswith("linux") and not (
            os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
        ):
            raise RuntimeError("No display. Use --no-window --video result.mp4")
        try:
            import cv2 as cv
        except ImportError as exc:
            raise RuntimeError(
                "Install the GUI extras with python -m pip install -e '.[play]'"
            ) from exc

    try:
        if a.video:
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Install ffmpeg for --video")
            a.video.parent.mkdir(parents=True, exist_ok=True)
            writer = subprocess.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{size[0]}x{size[1]}",
                    "-framerate",
                    str(a.fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                    str(a.video),
                ],
                stdin=subprocess.PIPE,
            )

        def show(image):
            nonlocal opened
            if image.size != size or image.mode != "RGB":
                raise ValueError("Invalid RGB frame")
            if writer:
                writer.stdin.write(image.tobytes())
            if cv is None:
                return True
            # Defer the desktop window until all mesh assets and frame 1 are ready.
            if not opened:
                cv.namedWindow(name, cv.WINDOW_NORMAL | cv.WINDOW_GUI_NORMAL)
                cv.setMouseCallback(name, lambda *event: a.view.mouse(cv, *event))
                cv.resizeWindow(name, 1440, 675)
                opened = True
            frame = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
            cv.imshow(name, frame)
            key = cv.waitKey(1) & 255
            if key in (ord("d"), ord("D")):
                a.raw_tof = not a.raw_tof
            if key in (ord("r"), ord("R")):
                a.view.reset_camera()
            if key == 32 and a.uwb != "stream":
                cv.putText(
                    frame,
                    "PAUSED",
                    (image.width - 210, 116),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (70, 200, 255),
                    2,
                )
                cv.imshow(name, frame)
                while cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) >= 1:
                    key = cv.waitKey(50) & 255
                    if key in (27, 32, ord("q")):
                        break
            return (
                key not in (27, ord("q"))
                and cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) >= 1
            )

        yield show if writer or not a.native else None
    finally:
        if a.view is not None:
            a.view.close()
        if opened:
            cv.destroyWindow(name)
        if writer:
            try:
                writer.stdin.close()
            finally:
                code = writer.wait()
            if code and sys.exc_info()[0] is None:
                raise RuntimeError(f"ffmpeg exited with code {code}")


def _numpy(tensor):
    return tensor.detach().cpu().numpy() if tensor is not None else None


def controls(a):
    if a.no_window:
        return ""
    pause = "" if a.uwb == "stream" else "Space pause    /    "
    return "Drag orbit    /    Scroll zoom    /    R reset    /    " + pause + "Q quit"


def panel(
    task,
    obs,
    tap,
    nav,
    prediction,
    method,
    episode,
    scene,
    supervised,
    hints,
    *,
    view,
    course,
    backend,
    layout,
    contrast,
    stats=None,
    pixel=None,
):
    """Join telemetry only after act_with_scores. The mesh is display-only."""
    from ..play_dashboard import dashboard

    kind, scores, selected = prediction
    support = None
    if scores is not None and "foothold_map" in obs and scores.shape == (4, 25):
        supported = obs["foothold_map"][0, ..., 1] > 0
        scores = scores.masked_fill(~supported, torch.nan)
        support = supported.sum(-1).tolist()
    depth, age = tap.read(task.camera)
    sensor = task.camera.sensor
    runtime = task.odom.corrector
    mode = "Analytic" if runtime is None else f"GRU gain {runtime.gain:.2f}"
    return dashboard(
        view=view,
        course=course,
        backend=backend,
        method=method,
        stage=scene,
        episode=episode,
        time_s=nav.tick * DT,
        controls=hints,
        depth=depth,
        age=age,
        stamp=float(task.camera.actor.stamp[0]),
        limits=(sensor.min_depth, sensor.max_depth),
        contrast=contrast,
        pixel=pixel,
        grid=_numpy(obs["grid"][0]),
        nav=nav,
        goal=_numpy(task.goals[0]),
        distance=float(obs["goal"][0, 2].expm1()),
        odom=mode,
        kind=kind,
        scores=_numpy(scores),
        selected=_numpy(selected),
        support=support,
        supervised=supervised,
        layout=layout,
        stats=stats,
    )


def render(
    task,
    obs,
    tap,
    nav,
    prediction,
    method,
    episode,
    scene,
    supervised,
    hints,
    *,
    a=None,
):
    from ..play_scene import _articulation, _links
    from ..toy_overlay import render_course

    robot = task._robot
    body = robot.data.body_link_pose_w.torch[0].clone()
    body[:, :3] -= task.origin[0]
    poses = _numpy(body)
    boxes = _numpy(task.boxes[0])
    goal = _numpy(task.goals[0])
    links = _links(robot.body_names, poses)
    legs = _articulation(links)
    feet = [
        legs[leg][4] if leg in legs else (np.nan,) * 3
        for leg in ("FL", "FR", "RL", "RR")
    ]
    pose = None
    if "BASELINK" in links:
        xyz, rot = links["BASELINK"]
        pose = (*xyz[:2], math.atan2(rot[1, 0], rot[0, 0]))
    layouts = getattr(task, "layouts", None)
    parts = 2 if layouts is not None else 1
    layout = (
        f"Seed {a.layout_seed if a.layout_seed is not None else a.seed}" if a else ""
    )
    if layouts is not None and int(layouts.variants[0]) >= 0:
        layout += f"   /   Variant {int(layouts.variants[0])}"
    course = render_course(
        boxes, goal, pose, feet, size=(660, 252), parts_per_toy=parts, touching=None
    )
    renderer = getattr(a, "view", None)
    view = (
        renderer.render(robot.body_names, poses, boxes, goal, parts)
        if renderer
        else None
    )
    return panel(
        task,
        obs,
        tap,
        nav,
        prediction,
        method,
        episode,
        scene,
        supervised,
        hints,
        view=view,
        course=course,
        backend="Isaac Lab",
        layout=layout,
        contrast=not getattr(a, "raw_tof", False),
        pixel=getattr(renderer, "pixel", None),
    )


@torch.no_grad()
def play(env, model, data, a, nav, show, supervised):
    cfg = data["config"]
    task = env.command_manager.get_term("goal").state
    task.camera.total_steps = evaluation_ticks(cfg, data["iteration"], a.dr_mode)
    tap = DeliveredDepth(task.camera)
    task.play_navigation = nav
    attach_odom(task.odom, data, gain=a.odom_gain)
    method = cfg.get("placement", {}).get("method", "PFF15" if "pff" in cfg else "LoNG")
    if getattr(model, "risk_field", None) is not None and model.risk_field.enabled:
        method = "LoNG Risk"
    title = f"{method} / {cfg.get('foothold_control', 'free')} / #{data['iteration']}"
    obs, _ = env.reset()
    native = None
    if a.native:
        from .play_native import NativePlay

        native = NativePlay(env, a.no_window)
    tick = 0
    episode = 1
    state0 = model.initial_state if "pff" in cfg else model.initial_actor_state
    state = state0(1)
    deadline = time.perf_counter()
    while episode <= a.episodes:
        policy = obs["policy"]
        action, state, *prediction = act_with_scores(
            model, policy, state, task.placement_trace
        )
        if native is not None:
            if not native.update(task, tap):
                return
            if show and tick % (50 // a.fps) == 0 and not show(native.movie_frame()):
                return
        elif tick % (50 // a.fps) == 0:
            image = render(
                task,
                policy,
                tap,
                nav,
                prediction,
                title,
                episode,
                a.scene,
                supervised,
                controls(a),
                a=a,
            )
            if not show(image):
                return
        obs, _, term, trunc, info = env.step(action)
        if bool((term | trunc)[0]):
            row = info["episodes"][0]
            summary = {
                key: row.get(key)
                for key in (
                    "reason",
                    "duration_s",
                    "reached",
                    "settled",
                    "toy_events",
                    "odom_error_m",
                )
            }
            print(
                json.dumps({"episode": episode, **summary}, allow_nan=False), flush=True
            )
            episode += 1
            state = state0(1)
        tick += 1
        if not a.no_window or a.uwb == "stream":
            deadline += DT / a.speed
            now = time.perf_counter()
            time.sleep(max(0, deadline - now))
            if now - deadline > 0.2:
                deadline = now


def main(argv=None):
    a = parse(argv)
    nav = navigation(a)
    data = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg = data["config"]
    upgrade_tof(cfg)
    if (
        cfg.get("actor_schema") != "t1-odo-z-v1"
        or "toy" not in cfg
        or cfg.get("backend") != "isaaclab"
    ):
        raise ValueError("Expected an Isaac Lab T1 sensor-only toy checkpoint")
    if (
        (cfg["camera"]["width"], cfg["camera"]["height"]) != (288, 190)
        or cfg["isaac"]["camera_name"] != "tof_main"
        or cfg["isaac"]["depth_mode"] != "axial"
    ):
        raise ValueError("Expected the axial 288x190 main ToF")
    sensor = cfg["camera"]
    if (sensor["min_depth"], sensor["max_depth"]) != (0.25, 6.0):
        print(
            f"WARNING: using checkpoint ToF {sensor['min_depth']:g}–{sensor['max_depth']:g} m "
            "instead of T1 0.25–6 m.",
            flush=True,
        )
    from .course_progress import set_memory_ttl

    set_memory_ttl(cfg, a.spatial_ttl_s)
    if cfg.get("foothold_control") == "spatial":
        print(f"Spatial memory {cfg.get('spatial_ttl_s', 6.0):g} s", flush=True)
    supervised = supervision_hint(data)
    try:
        a.saved_scene = checkpoint_scene(data)
    except ValueError:
        if a.scene is None:
            raise
        a.saved_scene = "unknown"
    a.scene = a.scene or a.saved_scene
    cfg.pop("warmup_stage", None)  # The viewer uses one environment and an independent scene.
    if cfg.get("precision_stage") and a.backend != "isaaclab":
        raise ValueError("Use --backend isaaclab for the Precision parking controller")
    if cfg.get("leg_trial") == "precision" and (
        a.backend != "isaaclab" or a.scene in EVAL_SCENES[: len(TOY_COUNTS)]
    ):
        raise ValueError("V19 precision requires the Isaac Lab empty-scene command generator")
    print(
        f"Checkpoint {a.saved_scene} | Play {a.scene} | Actor #{data['iteration']}",
        flush=True,
    )
    if supervised is False and a.scene in EVAL_SCENES[: len(TOY_COUNTS)]:
        print(
            "WARNING: saved in an empty stage. Playing with toys does not train the avoidance head.",
            flush=True,
        )
    layout = a.seed if a.layout_seed is None else a.layout_seed
    scene = cfg["toy"]["scene"]
    if a.random_shapes is not None:
        scene["random_shapes"] = a.random_shapes
    scene.update(
        name=a.scene,
        layout_seed=layout,
        layout_variant=-1 if a.layout_variant is None else a.layout_variant,
    )
    cfg["isaac"].update(
        layout_seed=layout,
        warmup=False,
        evaluation_dr=a.dr_mode,
        play_single_window=not a.native,
    )
    cfg["train"].update(device=a.device, num_envs=1)
    setup(a.device, 1, a.seed)
    model = make_model(cfg, a.device).eval()
    model.load_state_dict(data.pop("model"), strict=True)
    data.pop("optimizer", None)
    print(
        f"Scene {a.scene} | UWB {a.uwb} gain {a.uwb_gain} | geometry supervision {supervised}",
        flush=True,
    )
    if a.backend == "mujoco":
        from ..mujoco_play import simulate

        with output(a) as show:
            simulate(model, data, a, nav, show, supervised)
        return
    if (
        a.native
        and not a.no_window
        and sys.platform.startswith("linux")
        and not os.getenv("DISPLAY")
    ):
        raise RuntimeError(
            "Newton GL needs DISPLAY. Use --no-window --video result.mp4 for offscreen Play."
        )
    options = {"native_play": a} if a.native else {}
    with launch_toy(cfg, a.seed, **options) as env, output(a) as show:
        play(env, model, data, a, nav, show, supervised)


if __name__ == "__main__":
    main()
