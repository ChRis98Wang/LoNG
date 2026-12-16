"""Exercise the tensor-only Isaac task helpers without launching Isaac Sim."""
import math
from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.task import (elevation, goal_features, ground_clearance, lift_bias,
                                reward, sample_goals, terrain_targets)


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


def test_goal_zero_distance_and_heading(device):
    delta = torch.tensor([[0., 0.], [3., -4.]], device=device)
    heading = torch.tensor([0., -math.pi / 2], device=device)
    features = goal_features(delta, heading)
    expected = delta.new_tensor([[0, 0, 0, 1, 0],
                                 [3/math.sqrt(25.01), -4/math.sqrt(25.01),
                                  math.log(6), 0, -1]])
    torch.testing.assert_close(features, expected)


def test_seeded_goal_curriculum(device):
    ids = torch.arange(6, device=device).repeat_interleave(1024)

    def draw(warmup):
        rng = torch.Generator(device=device).manual_seed(72)
        return sample_goals(ids, generator=rng, warmup=warmup)

    regular = draw(False)
    warm = draw(True)
    torch.testing.assert_close(regular, draw(False))
    torch.testing.assert_close(regular[ids != 0], warm[ids != 0])
    assert regular.shape == (len(ids), 3) and regular.device == ids.device
    assert (regular[ids == 0, :2].norm(dim=-1) >= .8).all()
    flat = warm[ids == 0]
    radius = flat[:, :2].norm(dim=-1)
    assert ((radius == 0) & (flat[:, 2] == 0)).any()
    assert ((radius == 0) & (flat[:, 2].abs() >= .55)).any()
    assert ((radius > .5) & (radius < .8)).any()
    assert (radius > 1.).any()
    assert ((radius == 0) | (radius > .5)).all()
    for i, xmin, xmax, ymax in ((1, 2.35, 3.2, .18), (2, 2.35, 3.2, .18),
                                (3, 2.35, 3.2, .18), (4, 3.3, 4.8, .35),
                                (5, 3.95, 4.8, .35)):
        x, y, yaw = regular[ids == i].unbind(-1)
        assert ((x >= xmin) & (x <= xmax) & (y.abs() <= ymax) & (yaw.abs() <= .6)).all()


def test_padded_boxes_overlap_and_empty_shapes(device):
    boxes = torch.tensor([[[0, 0, 1, 1, .3], [1, 0, 1, .5, .4]],
                          [[0, 0, 1, 1, .2], [0, 0, 0, 0, 0.]]], device=device)
    points = boxes.new_tensor([[[-1, 1], [0, 0]], [[2, .5], [3, 3]]]).expand(2, -1, -1, -1)
    z = elevation(boxes, points)
    torch.testing.assert_close(z, boxes.new_tensor([[[.3, .4], [.4, 0]],
                                                   [[.2, .2], [0, 0]]]))
    assert elevation(boxes, points[:, 0, 0]).shape == (2,)
    assert elevation(boxes[:0], points[:0]).shape == (0, 2, 2)
    assert elevation(boxes[:, :0], points).count_nonzero() == 0
    with pytest.raises(ValueError):
        elevation(boxes, points[:1])


def test_body_yaw_rotates_all_privileged_queries(device):
    pos = torch.tensor([[2., -5., .45]], device=device)
    yaw = pos.new_tensor([math.pi / 2])
    feet = pos.new_tensor([[[1.9, -4.4, .1], [2., -5., .1],
                            [2., -5., .1], [2., -5., .1]]])
    boxes = pos.new_tensor([[[1.975, -4.475, .01, .01, .15],
                             [1.90, -4.50, .01, .01, .25]]])
    out = terrain_targets(boxes, pos, yaw, feet)
    assert out["terrain"].shape == (1, 1, 40, 30)
    assert out["wide"].shape == (1, 1, 32, 32)
    assert out["feet"].shape == (1, 4, 36)
    assert out["terrain"][0, 0, :27, 5:25].shape == (27, 20)
    torch.testing.assert_close(out["terrain"][0, 0, 18, 15], pos.new_tensor(.10))
    torch.testing.assert_close(out["wide"][0, 0, 18, 16], pos.new_tensor(.20))
    torch.testing.assert_close(out["feet"][0, 0, 0], pos.new_tensor(.10))
    torch.testing.assert_close(out["feet"][0, 1:], pos.new_full((3, 36), -.05))


def test_ground_clearance_accounts_for_rear_wheel_radius(device):
    pos = torch.tensor([[0., 0., .47]], device=device)
    feet = pos.new_tensor([[[1, 1, .022], [1, -1, .042],
                            [-1, 1, .17], [-1, -1, .07]]])
    boxes = pos.new_tensor([[[0, 0, .1, .1, .07], [-1, 1, .1, .1, .08]]])
    height, gap = ground_clearance(boxes, pos, feet)
    torch.testing.assert_close(height, pos.new_tensor([.4]))
    torch.testing.assert_close(gap, pos.new_tensor([[0., .02, .02, 0.]]))


def test_reward_gate_and_failure_channels(device):
    zeros = torch.zeros(4, device=device)
    feet = zeros[:, None].expand(-1, 4)
    action = zeros[:, None].expand(-1, 12)
    flag = torch.arange(4, device=device)
    cfg = {"clearance_m": .055, "contact_weight": .6, "clearance_weight": .35}
    r, error = reward(robot=cfg, distance=zeros, heading=zeros, speed=zeros,
                      tilt=zeros, angular=action[:, :3], force=feet + 5,
                      slip=feet, gap=feet, phase=SimpleNamespace(stance=feet, swing=feet),
                      action=action, previous=action, older=action, gate=(flag == 1) | (flag == 2),
                      near=flag == 2, failed=flag == 3, standing=flag == 2)
    torch.testing.assert_close(error, zeros)
    torch.testing.assert_close(r, zeros.new_tensor([[.02, 0.], [.02, .21],
                                                   [.02, .405], [-.98, -2.]]))


def test_ik_and_reward_agree_with_reference_backend(device):
    # The reference implementation imports MuJoCo. The other tests do not need it.
    pytest.importorskip("mujoco")
    from long_t1 import task as reference

    rng = torch.Generator(device=device).manual_seed(10)

    def sample(*shape):
        return torch.rand(17, *shape, device=device, generator=rng)

    phase = SimpleNamespace(stance=sample(4), swing=sample(4))
    inputs = dict(distance=sample(), heading=sample() * 2 - 1, speed=sample(),
                  tilt=sample(), angular=sample(3), force=sample(4) * 200,
                  slip=sample(4), gap=sample(4) * .24 - .12,
                  action=sample(12), previous=sample(12), older=sample(12),
                  gate=sample() < .7, near=sample() < .5, failed=sample() < .1,
                  standing=sample() < .4)
    cfg = {"clearance_m": .055, "contact_weight": .6, "clearance_weight": .35}
    actual = reward(robot=cfg, phase=phase, **inputs)
    expected = reference.reward(
        robot=cfg, phase=SimpleNamespace(stance=phase.stance.cpu(), swing=phase.swing.cpu()),
        **{k: v.cpu().numpy() for k, v in inputs.items()})
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result, result.new_tensor(target), atol=1e-6, rtol=1e-5)
    bias = lift_bias(phase.swing, .055)
    baseline = reference.lift_bias(phase.swing.cpu().numpy(), .055)
    torch.testing.assert_close(bias, bias.new_tensor(baseline), atol=1e-6, rtol=1e-5)
