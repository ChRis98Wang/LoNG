import pytest
import torch

from long_t1.tof import ToFGrid


def poses(n):
    body = torch.eye(4).repeat(n, 1, 1)
    body[:, 2, 3] = 0.40
    camera = body.clone()
    camera[:, :3, :3] = torch.tensor([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    camera[:, :2, 3] = 0.025
    return camera, body


def test_motion_compensation_and_source_immutability():
    sensor = ToFGrid(1, 1, 1, 1, 1, 0, 0)
    camera, body = poses(1)
    depth = torch.tensor([[[[0.5]]]])
    sensor.push(depth, camera, 0.0)
    camera.zero_()
    depth.zero_()
    grid, timing = sensor.observe(body, 0.0)
    assert grid.shape == (1, 2, 40, 30)
    assert grid[0, 0, 18, 15] == pytest.approx(0.40)
    assert timing.tolist() == [[0.0, 1.0]]

    # Move forward 10 cm, up 5 cm and turn left 90 degrees.
    body[0, :3, 3] = torch.tensor([0.1, 0, 0.45])
    body[0, :2, :2] = torch.tensor([[0, -1], [1, 0]])
    grid, timing = sensor.observe(body, 0.02)
    assert grid[0, 0, 8, 6] == pytest.approx(0.35)
    assert grid[:, 1].sum() == 1
    torch.testing.assert_close(timing, torch.tensor([[0.02, 0.0]]))


def test_axial_and_radial_represent_same_point():
    camera, body = poses(1)
    maps = []
    for mode, d in (("radial", 0.5), ("axial", 0.4)):
        sensor = ToFGrid(1, 1, 2, 4/3, 1, 0, 0, depth_mode=mode)
        sensor.push(torch.tensor([[[0, d]]]), camera, 0.0)
        maps.append(sensor.observe(body, 0.0)[0])
    torch.testing.assert_close(*maps)
    assert maps[0][0, 1, 16, 9] == 1


def test_highest_return_unknown_and_negative_height():
    sensor = ToFGrid(3, 3, 1, 1, 2, 0, 0)
    camera, body = poses(3)
    depth = torch.tensor([[0.5, 0.5, 0.5], [float("inf"), float("nan"), 0.5],
                          [0.05, 0.0, 5.1]]).unsqueeze(-1)
    sensor.push(depth, camera, 0)
    grid, _ = sensor.observe(body, 0)
    assert grid[0, 0, 18, 15] == pytest.approx(0.40)
    assert grid[1, 0, 18, 15] == pytest.approx(-0.1)
    assert grid[:, 1].sum(dim=(1, 2)).tolist() == [1, 1, 0]
    assert grid[2].count_nonzero() == 0
    assert grid.isfinite().all()


def test_async_duplicates_dropouts_reset_and_late_packets():
    sensor = ToFGrid(2, 1, 1, 1, 1, 0, 0, max_age=0.15)
    camera, body = poses(2)
    d = torch.full((2, 1, 1), 0.50)
    t = 1_800_000_000.0
    assert sensor.observe(body, t)[0].count_nonzero() == 0
    sensor.push(d, camera, [t, t + 0.02])
    _, timing = sensor.observe(body, t)
    assert timing[:, 1].tolist() == [1, 0]  # never expose a future frame
    assert sensor.push(d + 0.2, camera, [t, t - 0.02]).tolist() == [False, False]
    grid, timing = sensor.observe(body, t + 0.02)
    assert timing[:, 1].tolist() == [0, 1]
    assert grid[:, 1, 18, 15].tolist() == [1, 1]
    sensor.reset([True, False], now=t + 0.04)
    assert not sensor.push(d, camera, t + 0.03, mask=[True, False]).any()
    grid, timing = sensor.observe(body, t + 0.06)
    assert grid[:, 1].sum(dim=(1, 2)).tolist() == [0, 1]
    torch.testing.assert_close(timing, torch.tensor([[0.15, 0.0], [0.04, 0.0]]))
    sensor.push(d, camera, t + 0.10, mask=[True, False])
    grid, timing = sensor.observe(body, t + 0.2)
    assert grid[:, 1].sum(dim=(1, 2)).tolist() == [1, 0]
    assert timing[:, 1].tolist() == [1, 0]


def test_grid_limits_and_flat_ground_mask():
    sensor = ToFGrid(4, 1, 1, 1, 1, 0, 0)
    camera, body = poses(4)
    camera[:, 0, 3] = torch.tensor([-0.9, 1.1, 0.0, 0.0])
    camera[:, 1, 3] = torch.tensor([0.0, 0.0, -0.75, 0.75])
    camera[:, 2, 3] = 0.0
    sensor.push(torch.full((4, 1, 1), 0.5), camera, 0.0)
    grid, _ = sensor.observe(body, 0.0)
    assert grid[:, 1].sum(dim=(1, 2)).tolist() == [1, 0, 1, 0]
    assert grid[:, 0].count_nonzero() == 0
