"""V19 command kinematics and policy replay. These tests do not measure touchdown accuracy."""

import math

import pytest
import torch

from long_t1.leg_servo import inverse_centres, swing_envelope
from long_t1.lock import LockedPlacementHead
from long_t1.odometry import foot_centres, rotation

SCALE = (0.20, 0.28, 0.32)


def phase(*p):
    angle = math.tau * torch.tensor(p)
    return torch.stack((angle.sin(), angle.cos()), -1).repeat(1, 4)


def inputs(*p):
    n = len(p)
    x = torch.zeros(n, 47)
    x[:, 8] = -1
    return {
        "phase": phase(*p),
        "proprio": x,
        "goal": torch.zeros(n, 5),
        "odom_pose": torch.zeros(n, 3),
        "foothold_map": torch.zeros(n, 4, 25, 2),
    }


def route(xy):
    return torch.cat((torch.ones(*xy.shape[:2], 3), xy), -1)


def test_analytic_inverse_handles_t1_offsets_and_unreachable_points():
    head = LockedPlacementHead(32, "clearance", SCALE, False, whole_leg=True)
    rng = torch.Generator().manual_seed(71)
    q = head.home + head.scale * (2 * torch.rand(256, 12, generator=rng) - 1)
    torch.testing.assert_close(inverse_centres(foot_centres(q)), q, rtol=0, atol=2e-6)
    xyz = torch.stack((torch.zeros(4, 3), torch.ones(4, 3))).requires_grad_()
    result = inverse_centres(xyz)
    result.sum().backward()
    assert result.isfinite().all() and xyz.grad.isfinite().all()


@pytest.mark.parametrize("axis", [0, 1])
def test_60mm_target_has_authority_in_both_directions_at_home(axis):
    head = LockedPlacementHead(32, "clearance", SCALE, False, whole_leg=True)
    legacy = LockedPlacementHead(32, "clearance", SCALE, False)
    xy = foot_centres(head.home.expand(2, 12))[..., :2].clone()
    xy[:, :, axis] += torch.tensor([[0.06], [-0.06]])
    obs = inputs(0.98, 0.98)
    base = torch.zeros(2, 12)
    delta, _ = head.feedback(route(xy), obs, base)
    old, _ = legacy.feedback(route(xy), obs, base)
    fk = foot_centres(head.home + head.scale * delta)
    error = (fk[..., :2] - xy).norm(dim=-1)
    old_error = (foot_centres(head.home + head.scale * old)[..., :2] - xy).norm(dim=-1)
    assert (error < old_error).all() and error.max() < 0.002
    assert (fk[..., 2] - head.home_z).abs().max() < 0.002
    assert delta.abs().max() <= 0.90


def test_neutral_rejection_lift_phase_and_saturated_mean():
    head = LockedPlacementHead(32, "clearance", SCALE, False, whole_leg=True)
    obs = inputs(0.54, 0.60, 0.76, 0.80, 0.08, 0.20)
    weight, _ = swing_envelope(obs["phase"])
    assert 0 == weight[0, 0] < weight[1, 0] < weight[2, 0]
    assert weight[2, 0] > 0.99 and 0 < weight[4, 0] < 1 and not weight[5].any()
    xy = foot_centres(head.home.expand(6, 12))[..., :2]
    r = route(xy)
    r[:, 0, 2] = 0  # abstention
    r[:, 1, 0] = 0  # no active route
    delta, _ = head.feedback(r, obs, torch.zeros(6, 12))
    lift = foot_centres(head.home + head.scale * delta)[..., 2] - head.home_z
    assert not delta[:, :6].any()
    assert 0.015 < lift[3, 2] <= 0.01801
    assert not delta[5].any()
    base = torch.zeros(6, 12)
    base[:, ::3] = 2.5
    delta, _ = head.feedback(r, obs, base)
    assert not delta[:, :6].any() and not delta[0].any()
    command = (base + delta).clamp(-1, 1)
    assert command[3, 6] < 0.7  # directional correction survives saturation
    assert (command - base.clamp(-1, 1)).abs().max() <= 0.90001


def test_tilted_leg_commands_use_horizontal_frame():
    head = LockedPlacementHead(32, "clearance", SCALE, False, whole_leg=True)
    obs = inputs(0.99)
    rot = rotation(torch.tensor([[0.07, -0.09, 0.0]]))
    obs["proprio"][:, 6:9] = -rot[:, 2]
    xy = (foot_centres(head.home) @ rot.transpose(1, 2))[..., :2] + torch.tensor(
        [0.02, -0.02]
    )
    delta, _ = head.feedback(route(xy), obs, torch.zeros(1, 12))
    landing = foot_centres(head.home + head.scale * delta) @ rot.transpose(1, 2)
    torch.testing.assert_close(landing[..., :2], xy, atol=2e-5, rtol=0)


class AuxiliaryHead(LockedPlacementHead):
    def scores(self, y, obs):
        return y.reshape(-1, 4, 75)

    def select(self, raw):
        assert (raw[..., 25:] == 3).all()
        return super().select(raw[..., :25])


def test_per_leg_requests_latch_across_wrap_and_replay_with_partial_reset():
    head = AuxiliaryHead(32, "clearance", SCALE, True, whole_leg=True)
    obs = inputs(0.54, 0.54, 0.8, 0.8, 0.01, 0.01)
    request = torch.zeros(6, 4, 2)
    request[:2, :, 0] = torch.tensor([7, 13, 25, -1])
    request[2:, :, 0] = 17
    request[:, :, 1] = 1
    request[:, 1, 1] = 0
    obs["step_request"] = request
    obs["odom_pose"][2:, 0] = 0.02
    done = torch.tensor([[False, True], [False, False], [False, False]])
    state = torch.zeros(3, 2, 32)
    y = torch.full((3, 2, 300), 3.0)
    base = torch.zeros(3, 2, 12, requires_grad=True)
    raw, delta, packed, routes, decision, nominal = head.execute(
        y, obs, state, done, base
    )
    assert raw.shape == (3, 2, 4, 75)
    assert routes[0, :, 2].tolist() == [1, 0, 0, 0]
    assert routes[:, 0, 1].tolist() == [7, 7, 7, 17, 7, 17]
    torch.testing.assert_close(routes[0, 0, 3:], nominal[0, 0] + head.grid.offsets[7])
    torch.testing.assert_close(
        decision[2, 0, 4:], routes[0, 0, 3:] - torch.tensor([0.02, 0])
    )
    assert delta[1, 0, :3].abs().sum() > 0 and not delta[1, 0, 3:].any()
    # A later request or a recomputed network choice cannot alter PPO replay.
    obs.pop("step_request")
    obs["foothold_map"][..., 1] = 1.0
    replay = head.execute(y, obs, state, done, base, replay=routes)
    torch.testing.assert_close(replay[1], delta)
    torch.testing.assert_close(replay[2], packed)
    replay[1].square().sum().backward()
    assert base.grad.isfinite().all() and head.adjust.grad.abs().sum() > 0


def test_whole_leg_onnx_without_training_requests(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class Servo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = LockedPlacementHead(
                32, "clearance", SCALE, True, whole_leg=True
            )

        def forward(self, target, proprio, phase, pose, base):
            obs = {"proprio": proprio, "phase": phase, "odom_pose": pose}
            return self.head.feedback(target, obs, base)[0]

    servo = Servo().eval()
    obs = inputs(0.80, 0.01)
    obs["phase"][1].zero_()
    xy = foot_centres(servo.head.home.expand(2, 12))[..., :2] + 0.03
    args = (
        route(xy),
        obs["proprio"],
        obs["phase"],
        obs["odom_pose"],
        torch.zeros(2, 12),
    )
    path = tmp_path / "servo.onnx"
    names = ["target", "proprio", "phase", "pose", "base"]
    torch.onnx.export(
        servo, args, path, input_names=names, dynamo=False, opset_version=18
    )
    runtime = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (result,) = runtime.run(
        None, {k: a.numpy() for k, a in zip(names, args, strict=True)}
    )
    torch.testing.assert_close(
        torch.from_numpy(result), servo(*args), atol=2e-5, rtol=0
    )
