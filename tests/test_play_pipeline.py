"""End-to-end sensor panel checks on CPU. Synthetic inputs, no physics or training."""

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from long_t1.isaac import play, toy_train
from long_t1.isaac.frames import HeadToF
from long_t1.isaac.task import goal_features
from long_t1.model import LoNG
from long_t1.play_scores import act_with_scores
from long_t1.play_sensors import DeliveredDepth, PlayNavigation, StreamReader
from long_t1.uwb import UWB

ROOT = Path(__file__).parents[1]


def config():
    return toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(ROOT / "configs/toy_isaac.yaml")
    )


def test_tap_tracks_only_delivered_noisy_depth_and_resets():
    cfg = config()
    for mode in ("light", "heavy"):
        cfg["toy"]["domain_randomization"]["visual"][mode]["delay_ms"] = [40]
    camera = HeadToF(cfg, 1, "cpu", True)
    tap = DeliveredDepth(camera)
    camera.reset(torch.arange(1))
    body = torch.eye(4)[None]
    raw = torch.ones(1, 190, 288)
    noisy = raw + 0.12
    camera.corrupt_frame = lambda *_: (noisy, body)
    for tick in range(8):
        camera.sample(lambda: (raw, body), body, body, body)
        depth, age = tap.read(camera)
        if tick < 2:
            assert depth is age is None
        else:
            np.testing.assert_allclose(depth, 1.12 if tick < 7 else 1.62)
            assert age == pytest.approx(0.02 * (tick if tick < 7 else tick - 5))
        if tick == 0:
            noisy.add_(0.5)
    camera.reset(torch.arange(1))
    assert tap.read(camera) == (None, None)


@pytest.mark.parametrize("gain", [0.0, 0.2])
def test_stream_uses_xy_for_goal_only(gain):
    read, write = os.pipe()
    try:
        os.write(write, b"bad\n0,12,8.1,1\n")
        nav = PlayNavigation(
            UWB("stream", gain=gain, origin_xy=(12, 8), yaw_deg=90, latency_s=0),
            StreamReader(read),
        )
        command = torch.tensor([[2.0, 0.0, 0.0]])
        odom = NS(
            pose=torch.tensor([[0.0, 0.0, 0.45]]), snapshot=lambda: torch.zeros(1, 3)
        )
        original = goal_features(command[:, :2], command[:, 2])
        adjusted = nav.goal(odom, command, original, None, torch.arange(1))
        assert nav.reader.dropped == 1 and nav.fix.xy == pytest.approx((0.1, 0.0))
        assert adjusted[0, 2].expm1().item() == pytest.approx(2 - 0.1 * gain)
        assert odom.pose[0, 0] == 0
        if gain == 0:
            assert adjusted is original
        nav.goal(odom, command, original, None, torch.arange(1))
        assert not nav.offset.any() and len(nav.trail) == 1
    finally:
        os.close(read)
        os.close(write)


@torch.no_grad()
def synthetic_frame():
    mj = pytest.importorskip("mujoco")
    xml = mj.MjModel.from_xml_path(str(ROOT / "long_t1/assets/t1.xml"))
    data = mj.MjData(xml)
    mj.mj_resetDataKeyframe(xml, data, 0)
    mj.mj_forward(xml, data)
    names = [xml.body(i).name for i in range(1, xml.nbody)]
    links = torch.tensor(
        np.column_stack((data.xpos[1:], data.xquat[1:, [1, 2, 3, 0]])),
        dtype=torch.float32,
    )
    camera = HeadToF(config(), 1, "cpu", False)
    tap = DeliveredDepth(camera)
    camera.reset(torch.arange(1))
    body = torch.eye(4)[None]
    body[0, 2, 3] = float(data.qpos[2])
    boxes = torch.tensor(
        [
            [
                [0.56, 0.145, 0.06, 0.06, 0.10],
                [0.73, -0.1, 0.07, 0.065, 0.08],
                [1.05, 0.23, 0.055, 0.06, 0.11],
                [1.33, -0.15, 0.06, 0.06, 0.065],
            ]
        ]
    )
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    command = torch.tensor([[1.8, 0.07, 0.0]])
    nav = PlayNavigation(UWB("sim", noise_m=0.02, latency_s=0.10, seed=17))
    odom = NS(pose=body[:, :3, 3], snapshot=lambda: torch.zeros(1, 3), corrector=None)
    for i in range(13):
        depth, cam = camera._analytic_depth(body[:, :3, 3], q, boxes)
        grid, timing, _ = camera.sample(
            lambda depth=depth, cam=cam: (depth, cam), body, cam, body
        )
        goal = nav.goal(
            odom,
            command,
            goal_features(command[:, :2], command[:, 2]),
            odom.pose,
            torch.arange(1) if i == 0 else None,
        )
    assert nav.fix.xy is not None and tap.read(camera)[0] is not None
    robot = NS(body_names=names, data=NS(body_link_pose_w=NS(torch=links[None])))
    task = NS(
        _robot=robot,
        origin=torch.zeros(1, 3),
        camera=camera,
        goals=command,
        boxes=boxes,
        odom=odom,
    )
    obs = {
        "grid": grid,
        "timing": timing,
        "proprio": torch.zeros(1, 47),
        "goal": goal,
        "phase": torch.tensor([[-1.0, 0.0] * 4]),
    }
    obs["proprio"][0, 8] = -1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(209)
        model = LoNG(512, use_risk_field=True).eval()
    _, _, *pred = act_with_scores(model, obs, model.initial_actor_state(1))
    return play.render(
        task, obs, tap, nav, pred, "UNTRAINED RISK", 1, "SYNTHETIC CHECK", False, ""
    )


def test_render_and_headless_movie(tmp_path):
    frame = synthetic_frame()
    assert frame.size == (1920, 900) and frame.mode == "RGB"
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Optional ffmpeg not available")
    path = tmp_path / "preview.mp4"
    argv = ["--dashboard", "--checkpoint", "unused.pt", "--no-window", "--video", str(path)]
    with play.output(play.parse(argv)) as show:
        for _ in range(3):
            assert show(frame)
    count = subprocess.check_output(
        [
            "ffprobe",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    assert int(count) == 3
    with pytest.raises(SystemExit):
        play.parse(argv)


def test_checkpoint_to_two_autoreset_episodes(monkeypatch, tmp_path, capsys):
    """The entry point runs the actual policy. Replace only Manager and the display."""
    from contextlib import nullcontext

    from long_t1.isaac.world import specification
    from long_t1.odometry import LegOdometry
    from long_t1.run import make_model

    cfg = config()
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["train"]["hidden"] = 64
    cfg["toy"]["scene"]["name"] = "curriculum"
    cfg["toy"]["curriculum"]["staged"] = True
    snapshot = tmp_path / "example.pt"
    torch.save(
        {
            "config": cfg,
            "iteration": 10,
            "curriculum": {"level": 13},
            "model": make_model(cfg, "cpu").state_dict(),
        },
        snapshot,
    )
    frames = []
    first = []

    class Manager:
        def __init__(self):
            self.command_manager = NS(get_term=lambda name: NS(state=self))
            self.placement_trace = None
            self.odom = LegOdometry(1, torch.tensor(specification()[1]), cfg["camera"])
            self.camera = HeadToF(cfg, 1, "cpu", False)
            self._robot = NS(
                body_names=[], data=NS(body_link_pose_w=NS(torch=torch.empty(1, 0, 7)))
            )
            self.goals = torch.tensor([[1.0, 0.0, 0.0]])
            self.origin = torch.zeros(1, 3)
            self.boxes = torch.zeros(1, 0, 5)

        def reset(self):
            ids = torch.arange(1)
            self.odom.reset(ids)
            self.camera.reset(ids)
            self.tick = 0
            return self.measure(ids), {}

        def measure(self, ids=None):
            x = torch.zeros(1, 44)
            x[0, 5] = -1
            proprio, goal, body, cam = self.odom.measure(
                x, torch.ones(1, 4), self.goals, ids
            )
            goal = self.play_navigation.goal(
                self.odom, self.goals, goal, self.origin, ids
            )
            grid, timing, _ = self.camera.sample(
                lambda: (torch.ones(1, 190, 288), cam), body, cam, body
            )
            return {
                "policy": {
                    "proprio": proprio,
                    "goal": goal,
                    "phase": torch.tensor([[-1.0, 0.0] * 4]),
                    "timing": timing,
                    "grid": grid,
                }
            }

        def step(self, act):
            if self.tick == 0:
                first.append(act.clone())
            self.tick += 1
            done = self.tick == 5
            obs = self.reset()[0] if done else self.measure()
            return (
                obs,
                None,
                torch.tensor([done]),
                torch.tensor([False]),
                {"episodes": [{"reason": "timeout"}] if done else []},
            )

    def launch(settings, seed):
        assert settings["toy"]["scene"]["name"] == "toy_empty_brake"
        assert settings["train"]["num_envs"] == 1
        return nullcontext(Manager())

    monkeypatch.setattr(play, "launch_toy", launch)
    monkeypatch.setattr(
        play,
        "output",
        lambda _: nullcontext(lambda image: frames.append(image.size) is None),
    )
    play.main(
        [
            "--dashboard",
            "--checkpoint",
            str(snapshot),
            "--device",
            "cpu",
            "--uwb",
            "sim",
            "--fps",
            "50",
            "--episodes",
            "2",
            "--no-window",
            "--video",
            str(tmp_path / "out.mp4"),
        ]
    )
    assert frames == [(1920, 900)] * 10
    assert capsys.readouterr().out.count('"reason": "timeout"') == 2
    torch.testing.assert_close(first[0], first[1], rtol=0, atol=0)
