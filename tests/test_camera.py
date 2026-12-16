import mujoco as mj
import numpy as np
import pytest
import torch

from long_t1.camera import CameraBatch


def fixture(n=1):
    m = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom type="plane" size="0 0 .1" group="0"/>
      <body name="BASELINK" pos="0 0 .4">
        <geom type="sphere" size=".05" pos=".2 0 -.2" group="1"/>
      </body>
    </worldbody></mujoco>""")
    data = [mj.MjData(m) for _ in range(n)]
    for d in data:
        mj.mj_forward(m, d)
    pose = np.repeat(np.eye(4)[None], n, axis=0)
    pose[:, 2, 3] = 0.4
    return [m] * n, data, pose


def camera(n=1, **kw):
    return CameraBatch(n, width=1, height=1, xyz=[0.025, 0.025, 0.0], pitch_deg=45, **kw)


def test_default_camera_uses_full_tof_frame():
    models, datas, pose = fixture()
    cam = CameraBatch(1)
    grid, timing = cam.step(models, datas, np.array([0]), pose)
    assert cam.sensor.rays.shape == (190, 288, 3)
    assert cam._depth.shape == (1, 190, 288)
    assert grid.shape == (1, 2, 40, 30)
    assert grid[0, 1].sum().item() == 468
    assert timing.tolist() == [[0., 1.]]


def test_real_plane_ignore_robot_geometry_and_capture_once(monkeypatch):
    models, datas, pose = fixture()
    cam = camera()
    calls = []
    capture = cam._capture

    def record(*args):
        calls.append(args[0])
        return capture(*args)

    monkeypatch.setattr(cam, "_capture", record)
    for tick, fresh in [(0, 1), (0, 0), (1, 0), (4, 0), (5, 1)]:
        grid, timing = cam.step(models, datas, np.array([tick]), pose)
        assert grid[0, 1, 16, 15] == 1
        assert grid[0, 0, 16, 15] == pytest.approx(0.0, abs=1e-6)
        assert timing[0, 1].item() == fresh
        assert timing[0, 0].item() == pytest.approx(0.02 * (tick % 5))
    assert calls == [0, 0]


def test_delay_motion_and_partial_reset():
    models, datas, pose = fixture(2)
    cam = camera(2, delay_steps=2)
    grid, _ = cam.step(models, datas, np.array([0, 0]), pose)
    assert not grid.any()
    cam.reset(np.array([True, False]))
    pose[1, 0, 3] += 0.1
    grid, timing = cam.step(models, datas, np.array([0, 2]), pose)
    assert not grid[0].any()
    assert grid[1, 1, 14, 15] == 1
    torch.testing.assert_close(timing[1], torch.tensor([0.04, 1.0]))
    _, timing = cam.step(models, datas, np.array([2, 4]), pose)
    torch.testing.assert_close(timing, torch.tensor([[0.04, 1.0], [0.08, 0.0]]))


def test_seeded_noise_and_dropped_frames():
    models, datas, pose = fixture()
    def first(**kw):
        return camera(noise_std=0.005, **kw).step(models, datas, np.array([0]), pose)

    a, _ = first(seed=7)
    assert torch.equal(a, first(seed=7)[0])
    assert not torch.equal(a, first(seed=8)[0])
    grid, timing = first(drop_prob=1)
    assert not grid.any()
    assert timing[0, 1] == 0


def test_delay_longer_than_capture_period_and_expiry():
    models, datas, pose = fixture()
    cam = camera(delay_steps=6, max_age=0.13)
    for tick in range(12):
        grid, timing = cam.step(models, datas, np.array([tick]), pose)
        usable = tick in (6, 11)
        assert bool(grid.any()) == usable
        assert bool(timing[0, 1]) == usable
