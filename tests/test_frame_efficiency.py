"""Optimized 10 Hz delivery must preserve 50 Hz observations, including delayed frames."""

from pathlib import Path

import pytest
import torch

from long_t1.isaac import toy_train
from long_t1.isaac.frames import FrameBuffer, HeadToF
from long_t1.odometry import rotation
from long_t1.spatial import SpatialMemory


@pytest.mark.parametrize("delays", [(2, 3, 4, 5, 6), (0, 5, 6, 9, 10), (2, 3), (0,)])
def test_delayed_address_reuse_matches_full_pose_reprojection(delays):
    cfg = toy_train.build_long_cfg_from_toy_yaml(
        toy_train.load_settings(
            Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
        )
    )
    toy_train.configure_placement(cfg, "probability")
    toy_train.configure_control(cfg, "spatial")
    for mode in ("light", "heavy"):
        cfg["toy"]["domain_randomization"]["visual"][mode]["delay_ms"] = [
            20 * k for k in delays
        ]

    n = 5
    # Feed pre-rasterized data to isolate packet delivery from ray tracing.
    camera = HeadToF(cfg, n, "cpu")
    camera.corrupt_frame = lambda grid, pose: (grid, pose)
    camera.raster = lambda grid, *_: grid
    camera.reset(torch.arange(n))
    camera.lag.copy_(torch.tensor(delays)[torch.arange(n) % len(delays)])
    actor, critic = (FrameBuffer(n, "cpu", 0.30) for _ in range(2))
    memory = SpatialMemory(n, "cpu")
    packets = []
    rng = torch.Generator().manual_seed(7)
    for k in range(26):
        if k in (3, 11, 18):
            ids = torch.tensor([1, 4])
            camera.reset(ids)
            actor.reset(ids)
            critic.reset(ids)
            memory.reset(ids, now=(k - 1) * 0.02)
            for *_, valid in packets:
                valid[ids] = False

        body = torch.eye(4).repeat(n, 1, 1)
        body[:, :3, 3] = torch.randn(n, 3, generator=rng) * 0.04
        body[:, 0, 3] += k * 0.008
        yaw = torch.arange(n) * 0.17 + k * 0.02
        body[:, :3, :3] = rotation(torch.stack((yaw * 0, yaw * 0, yaw), -1))
        truth = body.clone()
        truth[:, 0, 3] += 0.1
        now = k * 0.02
        if k % 5 == 0:
            raw = torch.rand(n, 2, 40, 30, generator=rng)
            raw[:, 1] = (raw[:, 1] > 0.6).float()
            raw[:, 0] *= raw[:, 1] * 0.06
            valid = torch.ones(n, dtype=torch.bool)
            critic.push(raw, truth, now, valid)
            packets.append((k, raw, body, valid))

        # Reference always revisits each packet and calculates both transforms
        # at delivery, with no age filter, precomputed addresses or critic bypass.
        for tick, grid, pose, valid in packets:
            actor.push(grid, pose, tick * 0.02, valid & (camera.lag == k - tick))
        g, t = actor.observe(body, now)
        fused = memory.fuse(actor.grid, actor.pose, actor.stamp, body, now, g, t)
        expected = (fused, t, critic.observe(truth, now)[0])
        actual = camera.sample(lambda d=raw, b=body: (d, b), body, body, truth)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(camera.pending) <= (max(delays) + 4) // 5
