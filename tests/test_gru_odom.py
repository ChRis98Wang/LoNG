"""Synthetic checks for the residual estimator. No simulator or camera truth is used."""

import math

import pytest
import torch

from long_t1.gru_odom import HORIZONS, ResidualOdomGRU, odom_loss


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1789)
        yield


def test_zero_residual_and_exact_step_replay_with_lane_resets():
    model = ResidualOdomGRU()
    x = torch.randn(21, 4, 51)
    h0 = model.initial_state(4).normal_()
    reset = torch.zeros(21, 4, dtype=torch.bool)
    reset[0, 2] = reset[7, 1] = reset[8, 1] = reset[-1, 3] = True
    with torch.no_grad():
        residual, final = model(x, h0, reset)
        assert not residual.any()
        assert final.shape == (1, 4, 128)
        model.head[-1].weight.normal_()
        residual, final = model(x, h0, reset)
        assert (residual.abs() <= model.scale).all()
        h = h0
        for i, sample in enumerate(x):
            h = h.masked_fill(reset[i][None, :, None], 0)
            expected, h = model.step(sample, h)
            torch.testing.assert_close(residual[i], expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(final, h)
        independent, _ = model(x[8:, 1:2], model.initial_state(1), reset[8:, 1:2])
        torch.testing.assert_close(
            residual[8:, 1], independent[:, 0], atol=1e-6, rtol=1e-5
        )


def test_rotate_before_adding_next_step_and_wrap_yaw():
    pred = torch.zeros(5, 1, 3, dtype=torch.double)
    pred[0, 0, 2] = math.pi / 2
    pred[1:, 0, 0] = 0.1
    target = pred.clone()
    target[0, 0, 2] = 0.0
    reset = torch.zeros(5, 1, dtype=torch.bool)
    _, metrics = odom_loss(pred, target, reset)
    # The two paths each go forward 40 cm, with headings 90 degrees apart.
    assert metrics["xy_5_m"].item() == pytest.approx(math.sqrt(2) * 0.4)
    assert metrics["yaw_5_rad"].item() == pytest.approx(math.pi / 2)
    assert metrics["xy_1_m"].item() == pytest.approx(0, abs=1e-12)
    assert "xy_25_m" not in metrics
    target[0, 0, 2] = pred[0, 0, 2] - math.tau
    loss, metrics = odom_loss(pred, target, reset)
    assert loss.item() < 1e-20 and metrics["yaw_5_rad"] < 1e-12


def test_window_counts_missing_labels_and_no_ghost_gradients():
    pred = torch.zeros(128, 2, 3, requires_grad=True)
    reset = torch.zeros(128, 2, dtype=torch.bool)
    reset[64, 0] = True
    valid = torch.ones_like(reset)
    valid[10, 1] = False
    target = torch.zeros_like(pred)
    target[10, 1] = torch.nan
    target[64:, 0, 0] = 0.001
    loss, metrics = odom_loss(pred, target, reset, valid)
    loss.backward()
    for k in HORIZONS:
        assert metrics[f"n_{k}"] == sum(
            max(0, size + 1 - k) for size in (64, 64, 10, 117)
        )
    assert torch.isfinite(loss)
    assert pred.grad[64:, 0].abs().sum() > 0
    assert torch.allclose(
        pred.grad[:64, 0], torch.zeros_like(pred.grad[:64, 0]), atol=1e-6
    )
    assert not pred.grad[:, 1].any()
    assert all(not v.requires_grad for v in metrics.values())
    loss, metrics = odom_loss(pred, target, reset, torch.zeros_like(valid))
    assert loss == 0 and all(v == 0 for v in metrics.values())
    assert not torch.autograd.grad(loss, pred)[0].any()


def test_synthetic_signed_wheel_bias_learning():
    model = ResidualOdomGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    def samples(t):
        x = torch.randn(t, 8, 51) * 0.02
        signs = torch.tensor([1.0, -1.0] * 4)
        x[..., 32:34] = signs[:, None] * 0.7
        x[..., 44:48] = torch.tensor([1.0, 0.0, 0.0, 1.0])
        x[..., -3:] = torch.tensor([0.005, 0.0, 0.0])
        target = x[..., -3:].clone()
        target[..., 0] += signs * 0.001
        reset = torch.zeros(t, 8, dtype=torch.bool)
        return x, target, reset

    for _ in range(20):
        x, target, reset = samples(25)
        residual, _ = model(x, model.initial_state(8), reset)
        loss, _ = odom_loss(x[..., -3:] + residual, target, reset)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert model.cell.weight_hh.grad.norm() > 0
    with torch.no_grad():
        x, target, reset = samples(100)
        residual, _ = model(x, model.initial_state(8), reset)
        _, initial = odom_loss(x[..., -3:], target, reset)
        _, learned = odom_loss(x[..., -3:] + residual, target, reset)
        assert initial["xy_100_m"].item() == pytest.approx(0.10, abs=1e-5)
        assert learned["xy_100_m"] < initial["xy_100_m"] * 0.6
