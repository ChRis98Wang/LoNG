"""Long odometry metrics bridge PPO chunks without extending training sequences."""

import math

import pytest
import torch

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.odom_runtime import OdomRuntime
from long_t1.odom_supervision import LONG_HORIZONS, OdomSupervisor


def supervisor():
    return OdomSupervisor(OdomRuntime(ResidualOdomGRU(), 2, 0.0))


def test_drift_counts_each_endpoint_once_and_never_crosses_reset():
    trainer = supervisor()
    for t in range(0, 1024, 128):
        truth = torch.zeros(128, 2, 3)
        truth[..., 0] = 0.001
        estimate = torch.zeros_like(truth, requires_grad=True)
        reset = torch.zeros(128, 2, dtype=torch.bool)
        reset[:, 1] = torch.arange(t, t + 128) == 312
        metrics = trainer._long_drift(estimate, truth, truth, reset)
        for h in LONG_HORIZONS:
            count = sum(
                end >= h and (lane == 0 or not (end - h < 312 < end))
                for end in range(t + 1, t + 129)
                for lane in range(2)
            )
            assert metrics[f"odo_n_{h}"] == count
            if count:
                assert metrics[f"odo_base_xy_{h}_m"] == pytest.approx(
                    0.001 * h, abs=1e-6
                )
                assert metrics[f"odo_gru_xy_{h}_m"] == 0
        assert all(
            len(tensor) <= 399 and not tensor.requires_grad
            for tensor in trainer._history
        )
        assert all(not value.requires_grad for value in metrics.values())


def test_heading_wrap_and_reset_at_chunk_boundary():
    trainer = supervisor()
    truth = torch.zeros(128, 1, 3)
    turn = truth.clone()
    turn[..., 2] = 0.01
    reset = torch.zeros(128, 1, dtype=torch.bool)
    for _ in range(4):
        result = trainer._long_drift(turn, truth, truth, reset)
    assert result["odo_base_yaw_400_rad"] == pytest.approx(2 * math.pi - 4)
    assert result["odo_gru_yaw_400_rad"] == 0
    reset[0] = True
    result = trainer._long_drift(turn, truth, truth, reset)
    assert all(result[f"odo_n_{h}"] == 0 for h in LONG_HORIZONS)


def test_64_step_rollouts_keep_128_step_training_and_emit_null_until_ready():
    trainer = supervisor()
    for block in range(8):
        trainer.begin()
        for tick in range(64):
            trainer.runtime.last_features = torch.zeros(2, 51)
            pos = torch.zeros(2, 3)
            pos[1, 0] = 0.001 * (64 * block + tick + 1)
            trainer.observe(pos, torch.zeros(2), None)
        metrics = trainer.update()
        if block % 2 == 0:
            assert metrics == {"odo_buffer_steps": 64}
            continue
        assert metrics["odo_steps"] == 128
        assert metrics["odo_updates"] == (block + 1) // 2
        assert metrics["odo_n_100"] == 29
        if block < 7:
            assert metrics["odo_n_400"] == 0
            assert metrics["odo_gru_xy_400_m"] is None
            assert metrics["odo_base_yaw_400_rad"] is None
    assert metrics["odo_n_400"] == 113
    assert metrics["odo_gru_xy_400_m"] == pytest.approx(0.4, abs=1e-6)
    assert metrics["odo_base_xy_400_m"] == metrics["odo_gru_xy_400_m"]
