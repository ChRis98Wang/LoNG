"""Lock the T1 front-window pose to the actual ray field, USD frame and Isaac Lab conventions."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.isaac.tof import TensorToF
from long_t1.run import load_config

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 288, 190
PITCH = math.radians(7.5)
FX = (WIDTH / 2) / math.tan(math.radians(43.5))
FY = (HEIGHT / 2) / math.tan(math.radians(29))


def first_ground_x() -> float:
    """Ground intersection of the lowest pixel row, using the physical camera height."""
    last_row_tilt = math.atan((HEIGHT / 2 - 0.5) / FY)
    return 0.286 + 0.386 / math.tan(PITCH + last_row_tilt)


@pytest.fixture
def camera():
    cfg = load_config(ROOT / "configs/t1.toml")
    assert cfg["isaac"]["camera_name"] == "tof_main"
    assert (cfg["camera"]["width"], cfg["camera"]["height"]) == (WIDTH, HEIGHT)
    cfg["camera"].update(noise_std=0.0, drop_prob=0.0, delay_steps=0)
    return TensorToF(cfg, 2, "cpu")


def test_exposed_pose_and_flat_ground_visibility(camera):
    # A 90-degree left turn must rotate both the camera centre and its optical axis.
    pos = torch.tensor([[0.0, 0.0, 0.4], [1.0, 2.0, 0.4]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [2**-0.5, 0.0, 0.0, 2**-0.5]])  # WXYZ at sensor boundary
    grid, _ = camera.update(pos, quat, torch.empty(2, 0, 5))
    pose = camera.sensor._camera
    torch.testing.assert_close(pose[:, :3, 3], torch.tensor([[0.286, 0.0, 0.386], [1.0, 2.286, 0.386]]))
    c, s = math.cos(PITCH), math.sin(PITCH)
    torch.testing.assert_close(pose[:, :3, 2], torch.tensor([[c, 0.0, -s], [0.0, c, -s]]))

    # With an even raster, the last pixel centre lies inside the lower FOV boundary.
    depth = camera.sensor._depth[0]
    hits = (camera.rays.view(HEIGHT, WIDTH, 3) * depth[..., None]) @ pose[0, :3, :3].T + pose[0, :3, 3]
    nearest = hits[..., 0][depth > 0].min().item()
    assert nearest == pytest.approx(first_ground_x(), abs=1e-6)
    assert nearest > 0.286 + 0.386 / math.tan(PITCH + math.radians(29))
    torch.testing.assert_close(grid[0], grid[1])
    assert grid.shape == (2, 2, 40, 30)
    # 5 cm grid spans [-0.4, 1.6) in X. The near frustum widens to the full grid.
    assert grid[0, 1].sum(-1).tolist() == [0] * 24 + [24, 26, 28] + [30] * 13
    assert grid[0, 1].sum() == 468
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

    half = PITCH / 2
    mount = RayCasterCameraCfg.OffsetCfg(
        pos=(0.286, 0.0, -0.014), convention="world", rot=(0.0, math.sin(half), 0.0, math.cos(half))
    )  # XYZW
    world = torch.tensor([mount.rot])
    ros = convert_camera_frame_orientation_convention(world, origin=mount.convention, target="ros")
    torch.testing.assert_close(camera.optical, matrix_from_quat(ros)[0])
    # Isaac Lab samples at (u+0.5,v+0.5), hence principal point (144,95).
    k = torch.tensor([[[FX, 0.0, WIDTH / 2], [0.0, FY, HEIGHT / 2], [0.0, 0.0, 1.0]]])
    pattern = PinholeCameraPatternCfg(width=WIDTH, height=HEIGHT)
    _, rays = pattern.func(pattern, k, "cpu")
    expected = rays[0] @ matrix_from_quat(world)[0].T
    actual = torch.nn.functional.normalize(camera.rays @ camera.optical.T)
    assert actual.shape == expected.shape == (WIDTH * HEIGHT, 3)
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=0.0)


def test_manager_task_registry_and_six_native_frames():
    pytest.importorskip("isaaclab")
    pytest.importorskip("isaaclab_tasks")
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab_tasks.utils import parse_env_cfg

    from long_t1.isaac import TASK_ID
    from long_t1.isaac.inspect_tof import capture
    from long_t1.isaac.t1_env_cfg import T1EnvCfg
    from long_t1.terrain import SCENES

    cfg = parse_env_cfg(TASK_ID, device="cpu", num_envs=1)
    assert isinstance(cfg, T1EnvCfg) and isinstance(cfg, ManagerBasedRLEnvCfg)
    assert cfg.scene.num_envs == 1
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert cfg.scene.lazy_sensor_update
    assert cfg.scene.tof_main.offset.pos == (0.0, 0.0, 0.0)
    frames, stats = capture(cfg.settings)
    assert tuple(frames) == SCENES
    assert all(frame.shape == (HEIGHT, WIDTH) for frame in frames.values())
    assert stats["mount"]["first_ground_x_m"] == pytest.approx(first_ground_x(), abs=1e-5)
    # All columns in a row have the same axial depth on a horizontal floor.
    min_slope = (0.386 / 5.0 - math.sin(PITCH)) / math.cos(PITCH)
    first_valid_row = math.ceil((HEIGHT - 1) / 2 + FY * min_slope)
    assert stats["flat"]["valid"] == WIDTH * (HEIGHT - first_valid_row) == 29952
    assert stats["post"]["valid"] > stats["flat"]["valid"]
    assert max(stats[name]["max_error_m"] for name in SCENES) < 5e-5
