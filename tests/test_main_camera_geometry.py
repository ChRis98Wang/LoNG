"""Lock the T1 front-window pose to the actual ray field, USD frame and Isaac Lab conventions."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.isaac.tof import TensorToF
from long_t1.run import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def camera():
    cfg = load_config(ROOT / "configs/t1.toml")
    assert cfg["isaac"]["camera_name"] == "tof_main"
    cfg["camera"].update(noise_std=0.0, drop_prob=0.0, delay_steps=0)
    return TensorToF(cfg, 2, "cpu")


def test_exposed_pose_and_flat_ground_visibility(camera):
    # A 90-degree left turn must rotate both the camera centre and its optical axis.
    pos = torch.tensor([[0.0, 0.0, 0.4], [1.0, 2.0, 0.4]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [2**-0.5, 0.0, 0.0, 2**-0.5]])  # WXYZ at sensor boundary
    grid, _ = camera.update(pos, quat, torch.empty(2, 0, 5))
    pose = camera.sensor._camera
    torch.testing.assert_close(pose[:, :3, 3], torch.tensor([[0.286, 0.0, 0.386], [1.0, 2.286, 0.386]]))
    pitch = math.radians(7.5)
    c, s = math.cos(pitch), math.sin(pitch)
    torch.testing.assert_close(pose[:, :3, 2], torch.tensor([[c, 0.0, -s], [0.0, c, -s]]))

    # With an even raster, the last pixel centre lies inside the lower FOV boundary.
    depth = camera.sensor._depth[0]
    hits = (camera.rays.view(42, 72, 3) * depth[..., None]) @ pose[0, :3, :3].T + pose[0, :3, 3]
    nearest = hits[..., 0][depth > 0].min().item()
    assert nearest == pytest.approx(0.81887934, abs=1e-6)
    assert nearest > 0.286 + 0.386 / math.tan(pitch + math.radians(29))
    torch.testing.assert_close(grid[0], grid[1])
    assert grid[0, 1].sum() == 346 and grid[0, 1, :24].sum() == 0
    assert grid[0, 0].abs().max() < 1e-6


def test_usd_optical_frame_matches_training(camera):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(ROOT / "long_t1/assets/t1.usda"))
    frame = stage.GetPrimAtPath("/T1/BASELINK/tof_main")
    pose = torch.tensor(list(map(list, UsdGeom.Xformable(frame).GetLocalTransformation()))).T
    torch.testing.assert_close(camera.offset, pose[:3, 3])
    torch.testing.assert_close(camera.optical, pose[:3, :3])


def test_all_rays_match_isaaclab_3_pinhole(camera):
    pytest.importorskip("isaaclab")
    from isaaclab.sensors import RayCasterCameraCfg
    from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
    from isaaclab.utils.math import (
        convert_camera_frame_orientation_convention,
        matrix_from_quat,
    )

    half = math.radians(7.5) / 2
    mount = RayCasterCameraCfg.OffsetCfg(
        pos=(0.286, 0.0, -0.014), convention="world", rot=(0.0, math.sin(half), 0.0, math.cos(half))
    )  # XYZW
    world = torch.tensor([mount.rot])
    ros = convert_camera_frame_orientation_convention(world, origin=mount.convention, target="ros")
    torch.testing.assert_close(camera.optical, matrix_from_quat(ros)[0])
    # Isaac Lab samples at (u+0.5,v+0.5), hence principal point (36,21).
    fx, fy = 36 / math.tan(math.radians(43.5)), 21 / math.tan(math.radians(29))
    k = torch.tensor([[[fx, 0.0, 36.0], [0.0, fy, 21.0], [0.0, 0.0, 1.0]]])
    pattern = PinholeCameraPatternCfg(width=72, height=42)
    _, rays = pattern.func(pattern, k, "cpu")
    expected = rays[0] @ matrix_from_quat(world)[0].T
    actual = torch.nn.functional.normalize(camera.rays @ camera.optical.T)
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=0.0)


def test_direct_task_registry_and_six_native_frames():
    pytest.importorskip("isaaclab")
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils import parse_env_cfg

    from long_t1.isaac import TASK_ID
    from long_t1.isaac.inspect_tof import capture
    from long_t1.isaac.t1_env_cfg import T1EnvCfg
    from long_t1.terrain import SCENES

    cfg = parse_env_cfg(TASK_ID, device="cpu", num_envs=1)
    assert isinstance(cfg, T1EnvCfg)
    assert cfg.scene.num_envs == 1
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert cfg.scene.lazy_sensor_update
    assert cfg.scene.tof_main.offset.pos == (0.0, 0.0, 0.0)
    frames, stats = capture(cfg.settings)
    assert tuple(frames) == SCENES
    assert all(frame.shape == (42, 72) for frame in frames.values())
    assert stats["mount"]["first_ground_x_m"] == pytest.approx(0.81887934, abs=1e-5)
    assert stats["flat"]["valid"] == 1656
    assert stats["post"]["valid"] > stats["flat"]["valid"]
    assert max(stats[name]["max_error_m"] for name in SCENES) < 5e-5
