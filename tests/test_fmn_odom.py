"""Independent parity checks for the T1 sensor adaptation of the FMN odometer."""

import math

import pytest
import torch

from long_t1.fmn_odom import FmnOdomGRU, fmn_loss, lt_pose_move, se2_inverse
from long_t1.model import mirror_obs


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_packed_replay_matches_step_values_and_gradients(device):
    torch.manual_seed(721)
    net = FmnOdomGRU().double().to(device)
    assert net.odo_encoder[0].bias.count_nonzero() == 0
    assert net.odo_gru_input.bias.count_nonzero() == 0
    encoder = net.odo_encoder[0].weight
    torch.testing.assert_close(
        encoder.T @ encoder,
        2 * torch.eye(111, dtype=encoder.dtype, device=device),
        atol=2e-6,
        rtol=2e-6,
    )
    ticks, batch = 13, 5
    x = torch.randn(
        ticks, batch, 47, device=device, dtype=torch.double, requires_grad=True
    )
    h = torch.randn_like(net.initial_state(batch))
    h[..., -1] = 1
    h.requires_grad_()
    reset = torch.rand(ticks, batch, device=device) < 0.25
    reset[:, 0] = False
    reset[:, 1] = True
    reset[0, 2] = True
    out, last = net(x, h, reset)
    single, state = [], h
    for sensors, start in zip(x, reset, strict=True):
        step, state = net.step(sensors, state.masked_fill(start[None, :, None], 0.0))
        single.append(step)
    single = torch.stack(single)
    torch.testing.assert_close(out, single, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(last, state, atol=1e-12, rtol=1e-10)
    assert last.shape == (1, batch, 513)
    assert out.shape == (ticks, batch, 6)
    assert out[reset].count_nonzero() == out[..., 3:].count_nonzero() == 0
    assert out[~reset].abs().sum() > 0
    assert (out[..., :3].abs() <= net.bounds).all()
    w, v = torch.randn_like(out), torch.randn_like(last)
    inputs = (h, *net.parameters())
    actual = torch.autograd.grad((out, last), inputs, (w, v))
    expected = torch.autograd.grad((single, state), inputs, (w, v))
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-9)


def test_t1_sensor_reflection_and_no_leakage_between_episodes():
    torch.manual_seed(12)
    net = FmnOdomGRU()
    x = torch.randn(8, 3, 47, requires_grad=True)
    # The actor includes velocity and wheel speed where the FMN paper
    # profile omits them. Left/right clocks may vary independently.
    clock = x[..., 42:46].unflatten(-1, (2, 2)).transpose(-1, -2).flatten(-2)
    zeros = torch.zeros(8, 3, 3)
    obs = {
        "proprio": torch.cat((zeros, x[..., :30], zeros[..., :2], x[..., 30:42]), -1),
        "goal": torch.zeros(8, 3, 5),
        "grid": torch.zeros(8, 3, 2),
        "timing": torch.zeros(8, 3, 1),
        "phase": torch.cat((clock, clock), -1),
    }
    reflected_obs = mirror_obs(obs)
    proprio = reflected_obs["proprio"]
    reflected_clock = (
        reflected_obs["phase"][..., :4]
        .unflatten(-1, (2, 2))
        .transpose(-1, -2)
        .flatten(-2)
    )
    mirrored = torch.cat(
        (proprio[..., 3:33], proprio[..., 35:], reflected_clock, x[..., 46:]), -1
    )
    torch.testing.assert_close(net.mirror(x), mirrored)
    reset = torch.zeros(8, 3, dtype=torch.bool)
    reset[4, 0] = True
    h = net.initial_state(3).requires_grad_()
    outputs, _ = net(x, h, reset)
    reflected, _ = net(mirrored, h, reset)
    assert outputs[0].count_nonzero() == 0
    torch.testing.assert_close(
        reflected[..., :3], outputs[..., :3] * net.reflection, atol=1e-9, rtol=1e-5
    )
    outputs[-1, :2].sum().backward()
    assert x.grad is None  # stop_gradient at the encoder input
    assert h.grad[:, 0].count_nonzero() == 0  # this lane reset mid-rollout
    assert h.grad[:, 1].abs().sum() > 0
    assert h.grad[:, 2].count_nonzero() == 0
    assert net.odo_encoder[0].weight.grad[:, :47].abs().sum() > 0
    assert net.odo_encoder[0].weight.grad[:, 47:].count_nonzero() == 0
    assert net.odo_head.weight.grad[3:].count_nonzero() == 0
    with pytest.raises(ValueError, match="47"):
        net(torch.zeros(8, 3, 51), h, reset)


def test_stones_layout_has_one_wait_and_64_masked_camera_columns():
    net = FmnOdomGRU()
    x = torch.randn(3, 47)
    x[:, 46] = -1.0
    observed = []
    hook = net.odo_encoder[0].register_forward_pre_hook(
        lambda layer, args: observed.append(args[0])
    )
    net.step(x, net.initial_state(3))
    hook.remove()
    assert observed[0].shape == (6, 111)
    assert observed[0][:, 47:].count_nonzero() == 0
    torch.testing.assert_close(observed[0][::2, :47], x)
    torch.testing.assert_close(observed[0][1::2, :47], net.mirror(x))


def _matrix(p):
    """Independent homogeneous-matrix reference implementation."""
    x, y, yaw = p.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    z = torch.zeros_like(c)
    return torch.stack((c, -s, x, s, c, y, z, z, z + 1.0), -1).unflatten(-1, (3, 3))


def _pose(m):
    return torch.stack(
        (m[..., 0, 2], m[..., 1, 2], torch.atan2(m[..., 1, 0], m[..., 0, 0])), -1
    )


def test_lt_pose_loss_matches_matrix_recurrence_and_gradients():
    torch.manual_seed(888)
    ticks, batch = 18, 4
    reset = torch.rand(ticks, batch) < 0.2
    reset[0, 0] = False
    target = torch.randn(ticks, batch, 3, dtype=torch.double) * 0.07
    init = torch.randn(batch, 3, dtype=torch.double)
    init[:, 2] = math.pi - 0.005
    init[reset[0]] = 0.0
    # Track the episode origin in the current body frame as synthetic truth.
    anchors = [_matrix(init)]
    for i in range(1, ticks):
        moved = torch.linalg.inv(_matrix(target[i])) @ anchors[-1]
        anchors.append(
            torch.where(reset[i, :, None, None], torch.eye(3).double(), moved)
        )
    truth = torch.stack(anchors)
    anchor = _pose(truth).requires_grad_()
    target.requires_grad_()
    labels = torch.cat((target.detach(), torch.zeros_like(target)), -1)
    pred = (labels + torch.randn_like(labels) * 0.005).requires_grad_()
    loss, terms = fmn_loss(pred, target, reset, anchor=anchor)
    partial, _ = fmn_loss(pred, target, reset, anchor=init)
    torch.testing.assert_close(loss, partial, atol=1e-12, rtol=1e-12)
    expected = [truth[0]]
    for i in range(1, ticks):
        body, ref = pred[i].chunk(2, -1)
        next_pose = torch.linalg.inv(_matrix(body)) @ expected[-1] @ _matrix(ref)
        expected.append(
            torch.where(reset[i, :, None, None], torch.eye(3).double(), next_pose)
        )
    error = torch.stack(expected) - truth
    # x, y and the first column of rotation (cos, sin).
    cumulative = error[..., :2, (2, 0)].square().mean()
    incremental = ((pred[1:] - labels[1:])[~reset[1:]] / 0.01).square().mean()
    torch.testing.assert_close(terms["odo_inc"], incremental)
    torch.testing.assert_close(terms["odo_sum"], cumulative)
    manual = cumulative * 10 + incremental
    torch.testing.assert_close(loss, manual)
    loss.backward()
    (grad,) = torch.autograd.grad(manual, pred)
    torch.testing.assert_close(pred.grad, grad, atol=1e-11, rtol=1e-10)
    assert anchor.grad is target.grad is None
    assert pred.grad[reset].count_nonzero() == pred.grad[0].count_nonzero() == 0
    moved = lt_pose_move(init, pred[1])
    torch.testing.assert_close(_matrix(moved)[~reset[1]], expected[1][~reset[1]])


def test_six_channel_denominator_and_invalid_samples():
    y = torch.zeros(6, 1, 3)
    reset = torch.tensor([True, False, False, False, True, False])[:, None]
    valid = torch.ones_like(reset)
    valid[2] = False
    x = torch.zeros(6, 1, 6)
    x[:, 0, 0] = 0.01
    x[2] = y[2] = float("nan")
    x.requires_grad_()
    value, stats = fmn_loss(x, y, reset, valid)
    # Only t=1 and t=5 are trained. Four pose columns, six step columns.
    assert stats["odo_inc"].item() == pytest.approx(1 / 6)
    assert stats["odo_sum"].item() == pytest.approx(2 * 0.01**2 / (5 * 4))
    value.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[[0, 2, 3, 4]].count_nonzero() == 0
    empty, _ = fmn_loss(x, y, reset, valid & False)
    assert empty.item() == 0
    assert torch.autograd.grad(empty, x)[0].count_nonzero() == 0


def test_fresh_home_does_not_reanchor_to_a_nonzero_first_label():
    x, y = torch.zeros(1, 2, 6), torch.zeros(1, 2, 3)
    anchor = torch.tensor([[[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    loss, _ = fmn_loss(x, y, torch.tensor([[True, False]]), anchor=anchor)
    assert loss.item() == pytest.approx(10 * 2**2 / 8)


def test_heading_wrap_agrees_at_pi_boundary_and_after_multiple_turns():
    poses = torch.zeros(4, 3, dtype=torch.double)
    poses[:, 2] = torch.tensor(
        [math.pi, -math.pi, 6 * math.pi + 0.1, -4 * math.pi - 0.2], dtype=torch.double
    )
    torch.testing.assert_close(
        se2_inverse(poses)[:, 2], poses.new_tensor([-math.pi, -math.pi, -0.1, 0.2])
    )
