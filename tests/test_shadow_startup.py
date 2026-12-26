"""Cold-start and runtime replay checks without a simulator or robot connection."""

import pytest
import torch

from long_t1.run import load_config, make_model
from long_t1.shadow import Shadow


@pytest.fixture
def replay():
    cfg = load_config()
    cfg["train"].update(device="cpu", hidden=32)
    cfg["camera"]["max_depth"] = 6.0
    cfg["actor_schema"] = "t1-odo-z-v1"
    return Shadow(cfg, make_model(cfg, "cpu"), [3.27, 0.0, 0.0])


def tick(replay, t, *, exposure=None, depth=None, yaw_rate=0.0):
    packet = {}
    if exposure is not None:
        packet = dict(depth_z=torch.ones(190, 288) if depth is None else depth, exposure=exposure)
    return replay.step(
        t, [0.0, 0.0, yaw_rate], [0.0, 0.0, -1.0], replay.home, torch.zeros(12), torch.zeros(2), **packet
    )


@pytest.mark.parametrize("delay", [0, 2, 3, 4, 5, 6])
def test_pose_history_starts_delayed_head_tof_without_advancing_policy(replay, delay):
    initial = replay.state.clone()
    for step in range(delay):
        assert tick(replay, 7.0 + step * 0.02, yaw_rate=1.0) is None
        assert replay.obs is None and not replay.fault
        torch.testing.assert_close(replay.state, initial)
    output = tick(replay, 7.0 + delay * 0.02, exposure=7.0, yaw_rate=1.0)
    assert output.shape == (12,) and output.isfinite().all()
    torch.testing.assert_close(replay.obs["timing"], torch.tensor([[delay * 0.02, 1.0]]))
    # The robot has turned during transmission. Use the orientation at capture.
    torch.testing.assert_close(replay.camera.actor.pose[0, :3, :3], torch.eye(3))
    assert replay.odom.rpy[0, 2].item() == pytest.approx(delay * 0.02)
    assert replay.obs["phase"].count_nonzero() == 0
    assert tick(replay, 7.0 + (delay + 1) * 0.02) is not None
    torch.testing.assert_close(replay.obs["timing"], torch.tensor([[(delay + 1) * 0.02, 0.0]]))


def test_ignore_in_flight_exposure_only_during_startup(replay):
    assert tick(replay, 1.0, exposure=0.94) is None
    assert tick(replay, 1.02) is None
    assert tick(replay, 1.04, exposure=1.0) is not None
    with pytest.raises(ValueError, match="out-of-order"):
        tick(replay, 1.06, exposure=0.98)
    with pytest.raises(RuntimeError, match="Reset"):
        tick(replay, 1.08, exposure=1.02)
    replay.reset([3.27, 0.0, 0.0])
    assert replay.obs is None
    assert tick(replay, 1.10, exposure=1.06) is None


@pytest.mark.parametrize("start_with_image", [False, True])
def test_timeout_latches_until_reset(replay, start_with_image):
    tick(replay, 0.0, exposure=0.0 if start_with_image else None)
    for step in range(1, 16):
        output = tick(replay, step * 0.02)
        assert (output is not None) == start_with_image
    with pytest.raises(ValueError, match="head ToF"):
        tick(replay, 0.32)
    with pytest.raises(RuntimeError, match="Reset"):
        tick(replay, 0.34, exposure=0.32)
    replay.reset([3.27, 0.0, 0.0])
    assert tick(replay, 0.36, exposure=0.36) is not None


@pytest.mark.parametrize("kind", ["zero", "nan", "single", "outside"])
def test_degenerate_image_faults_even_if_packet_is_fresh(replay, kind):
    tick(replay, 0.0, exposure=0.0)
    depth = torch.zeros(190, 288)
    if kind == "single":
        depth[95, 144] = 1.0
    elif kind == "outside":
        depth.fill_(6.0)
    elif kind == "nan":
        depth.fill_(torch.nan)
    with pytest.raises(ValueError, match="coverage"):
        tick(replay, 0.02, exposure=0.02, depth=depth)
    assert replay.fault
    with pytest.raises(RuntimeError, match="Reset"):
        tick(replay, 0.04, exposure=0.04)
