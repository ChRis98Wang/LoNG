"""Sensor-only traces for the odometry-aligned local terrain cache."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.isaac import toy_train
from long_t1.isaac.frames import FrameBuffer, HeadToF
from long_t1.spatial import SpatialMemory


def pose(n=1, *, x=0.0, y=0.0, z=0.4, yaw=0.0):
    body = torch.eye(4).repeat(n, 1, 1)
    c, s = math.cos(yaw), math.sin(yaw)
    body[:, :2, :2] = torch.tensor([[c, -s], [s, c]])
    body[:, :3, 3] = torch.tensor([x, y, z])
    return body


def frame(n=1, i=24, j=17, h=0.06):
    grid = torch.zeros(n, 2, 40, 30)
    grid[:, 0, i, j] = h
    grid[:, 1, i, j] = 1
    return grid


class Stream:
    def __init__(self, n=1, ttl_s=6.0):
        self.memory = SpatialMemory(n, "cpu", ttl_s=ttl_s)
        self.sensor = FrameBuffer(n, "cpu", 0.30)

    def step(self, body, now, new=None, *, capture=None, stamp=None, mask=None):
        s = self.sensor
        if new is not None:
            s.push(
                new,
                body if capture is None else capture,
                now if stamp is None else stamp,
                torch.ones(len(body), dtype=torch.bool) if mask is None else mask,
            )
        grid, timing = s.observe(body, now)
        fused = self.memory.fuse(s.grid, s.pose, s.stamp, body, now, grid, timing)
        return fused, grid, timing


def test_recall_from_exposure_through_rear_passage_and_expiry():
    # The robot moves 0.25 m/s. The only sighting was at x=.825, y=.125.
    # Head frames keep arriving, but now see only new floor farther ahead.
    stream = Stream()
    out, raw, timing = stream.step(
        pose(x=0.05), 0.20, frame(), capture=pose(), stamp=0.0
    )
    torch.testing.assert_close(out, raw)
    torch.testing.assert_close(timing, torch.tensor([[0.20, 1.0]]))
    for tick in range(11, 301):
        now = tick * 0.02
        body = pose(x=0.25 * now)
        new = frame(i=37, h=0.0) if tick % 5 == 0 else None
        out, raw, timing = stream.step(body, now, new)
        assert bool(timing[0, 1]) == (new is not None)
        if tick == 210:  # x=.825-1.05=-.225 in the current body frame.
            assert raw[0, 1, 3, 17] == 0
            assert out[0, 0, 3, 17].item() == pytest.approx(0.06)
            assert out[0, 1, 3, 17].item() == pytest.approx(0.30)
        if tick in (250, 300):
            # Behind x=-.40 the fixed policy crop cannot represent the rear point.
            assert out[0, 0].abs().max() < 1e-6
            points = torch.full((1, 4, 25, 2), 8.0)
            points[0, 2, 12] = torch.tensor([0.825 - 0.25 * now, 0.125])
            height, confidence = stream.memory.query(body, now, points)
            assert height.shape == confidence.shape == (1, 4, 25)
            if tick == 250:
                assert confidence.count_nonzero() == 1
                assert confidence[0, 2, 12].item() == pytest.approx(1 / 6)
                assert height[0, 2, 12].item() == pytest.approx(0.06)
            else:
                assert not confidence.any() and not height.any()


def test_arbitrary_camera_yaw_translation_and_body_height_without_resampling():
    stream = Stream()
    capture = pose(x=0.3, y=-0.4, z=0.38, yaw=math.pi / 2)
    stream.step(capture, 0.0, frame(), capture=capture)
    # Exposure point in odometry coordinates (0.175, 0.425); turning through
    # many headings must not smear it or add fresh evidence.
    for step in range(1, 13):
        body = pose(x=0.4, y=0.2, z=0.42, yaw=step * math.pi / 6)
        out, _, _ = stream.step(body, step * 0.02)
        xy = torch.tensor([[[-0.225, 0.225]]]) @ body[:, :2, :2]
        h, confidence = stream.memory.query(body, step * 0.02, xy)
        assert h.item() == pytest.approx(0.02, abs=1e-6)
        assert confidence.item() == pytest.approx(1 - step * 0.02 / 6)
    # Another frame arrives after the turn. Old toy and new floor both exist.
    out, _, _ = stream.step(pose(x=0.4, y=0.2, z=0.42), 0.26, frame(i=30, h=0.0))
    assert out[0, 1].count_nonzero() == 2
    assert out[0, 0, 3, 19].item() == pytest.approx(0.02, abs=1e-6)


def test_same_exposure_takes_max_but_new_floor_clears_and_unknown_does_not():
    stream = Stream()
    capture = pose(x=0.006, y=0.006, yaw=math.pi / 4)
    grid = frame(i=8, j=15, h=0.05)
    grid[0, :, 8, 14] = torch.tensor([0.08, 1.0])
    # Both capture centres map to the same fixed cell in odometry.
    stream.step(capture, 0.0, grid)
    points = torch.tensor([[0.025, 0.025]])
    h, _ = stream.memory.query(pose(), 0.0, points)
    assert h.item() == pytest.approx(0.08)
    blank = torch.zeros_like(grid)
    blank[0, :, 8, 15] = torch.tensor([torch.nan, 1.0])
    out, _, _ = stream.step(pose(), 0.1, blank)
    assert torch.isfinite(out).all()
    assert out[0, 0, 8, 15].item() == pytest.approx(0.08)
    out, _, _ = stream.step(pose(), 0.2, frame(i=8, j=15, h=0.0))
    assert out[0, 0, 8, 15] == 0 and out[0, 1, 8, 15] == 1
    out, _, _ = stream.step(pose(), 0.3, frame(i=35))
    assert out[0, 0, 8, 15] == 0 and 0 < out[0, 1, 8, 15] < 1


def test_no_stale_camera_revival_duplicate_refresh_or_future_writes():
    m = SpatialMemory(1, "cpu")
    b = pose()
    xy = torch.tensor([[0.825, 0.125]])
    fresh = torch.tensor([[0.0, 1.0]])
    start = 1_800_000_000.0  # FP32 seconds would lose the 100 ms differences.

    def fuse(stamp, now, exposure):
        packet_time = torch.tensor([start + stamp], dtype=torch.float64)
        return m.fuse(exposure, b, packet_time, b, start + now, exposure, fresh)

    assert not fuse(-0.35, 0.0, frame()).any()
    assert not fuse(0.01, 0.0, frame()).any()
    fuse(0.0, 0.0, frame())
    for stamp in [0.0, -0.01]:
        out = fuse(stamp, 0.1, frame(h=0.0))
        assert out[0, 0, 24, 17].item() == pytest.approx(0.06)
        assert out[0, 1, 24, 17].item() == pytest.approx(1 - 0.1 / 6)
    # Fresh packets containing no usable bins cannot maintain sensor health.
    assert not fuse(0.31, 0.31, torch.zeros_like(frame())).any()
    assert not m.query(b, start + 0.31, xy)[1].any()
    assert not fuse(0.30, 0.32, frame()).any()
    assert not m.query(b, start + 0.32, xy)[1].any()


def test_partial_reset_mask_and_asynchronous_stamps_do_not_cross_robots():
    stream = Stream(n=3)
    b = pose(3)
    times = torch.tensor([0.10, 0.15, 0.20], dtype=torch.float64)
    grid = frame(3)
    grid[:, 0, 24, 17] = torch.tensor([0.02, 0.05, 0.09])
    stream.step(b, times, grid, stamp=times)
    ids = torch.tensor([1])
    stream.sensor.reset(ids)
    stream.memory.reset(ids, now=0.21)
    out, _, _ = stream.step(
        b, 0.22, frame(3, h=0.0), stamp=0.19, mask=torch.tensor([False, True, False])
    )
    torch.testing.assert_close(out[:, 0, 24, 17], torch.tensor([0.02, 0.0, 0.09]))
    assert not out[1].any()
    out, _, _ = stream.step(b, 0.24, frame(3, i=35))
    assert out[0, 1, 24, 17] > 0 and out[2, 1, 24, 17] > 0
    assert out[1, 1, 24, 17] == 0 and out[1, 1, 35, 17] == 1


def test_wrapped_and_negative_coordinates_never_alias():
    stream = Stream()
    b = pose(x=-2.0, y=-3.0)
    stream.step(b, 0.0, frame())
    xy = torch.tensor(
        [[[0.825, 0.125], [4.825, 0.125], [0.825, -3.875], [torch.nan, 0.125]]]
    )
    _, confidence = stream.memory.query(b, 0.0, xy)
    torch.testing.assert_close(confidence, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    stream.step(pose(x=2.0, y=-3.0), 0.1, frame(h=0.03))
    h, confidence = stream.memory.query(b, 0.1, xy)
    torch.testing.assert_close(confidence, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    torch.testing.assert_close(h, torch.tensor([[0.0, 0.03, 0.0, 0.0]]))


def test_invalid_config_and_query():
    for kwargs in ({"max_age": 0.0}, {"ttl_s": 0.1}, {"ttl_s": float("inf")}):
        with pytest.raises(ValueError):
            SpatialMemory(1, "cpu", **kwargs)
    m = SpatialMemory(1, "cpu")
    with pytest.raises(ValueError):
        m.query(pose(), 0.0, torch.zeros(1, 4, 3))


def test_real_head_geometry_remembers_a_toy_after_it_leaves_view_without_critic_pose():
    """Analytic optical-Z ray cast only; no physics or learned weights."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = toy_train.build_long_cfg_from_toy_yaml(
            toy_train.load_settings(
                Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
            )
        )
        toy_train.configure_placement(cfg, "probability")
        toy_train.configure_control(cfg, "spatial")
        camera = HeadToF(cfg, 2, "cpu", corrupt=False)
        camera.reset(torch.arange(2))
        boxes = torch.tensor([[[1.025, 0.125, 0.065, 0.065, 0.06]]]).repeat(2, 1, 1)
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
        for k in range(251):
            body = pose(2, x=0.005 * k)
            if k % 5 == 0:
                depth, cam = camera._analytic_depth(body[:, :3, 3], quat, boxes)
            truth = body.clone()
            # Deliberately corrupt the privileged pose for only the second row.
            truth[1, 0, 3] += 4.0
            fused, timing, clean = camera.sample(
                lambda d=depth, c=cam: (d, c), body, cam, truth
            )
            if k == 0:
                assert depth.shape == (2, 190, 288)
                assert clean[0, 0].max() > 0.055 and clean[1, 0].abs().max() < 1e-5
        assert timing[:, 1].all() and clean[:, 0].abs().max() < 1e-5
        torch.testing.assert_close(fused[0], fused[1])
        # Five seconds later, the obstacle has passed behind the camera. The
        # current crop at x=-.225 m, y=.125 m reaches the left rear wheel.
        torch.testing.assert_close(fused[:, 0, 3, 17], torch.full((2,), 0.06))
        assert ((fused[:, 1, 3, 17] > 0) & (fused[:, 1, 3, 17] < 0.5)).all()
        camera.reset(torch.tensor([0]))
        h, support = camera.memory.query(
            body, 5.0, torch.tensor([[-0.225, 0.125]]).repeat(2, 1)
        )
        torch.testing.assert_close(h, torch.tensor([0.0, 0.06]))
        assert support[0] == 0 and support[1] > 0
    finally:
        torch.set_num_threads(threads)
