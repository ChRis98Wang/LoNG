import pytest
import torch

from long_t1.clock_ik import ik_targets
from long_t1.isaac.world import specification
from long_t1.odometry import foot_centres


def config(dtype=torch.float32):
    home = torch.tensor(specification()[1], dtype=dtype)
    scale = torch.tensor([0.20, 0.28, 0.32] * 4, dtype=dtype)
    return home, scale


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_roundtrip_including_front_toe_and_rear_wheels(dtype):
    home, scale = config(dtype)
    actions = (
        torch.rand(7, 3, 12, generator=torch.Generator().manual_seed(45), dtype=dtype)
        * 2
        - 1
    )
    actions[0, 0], actions[0, 1] = -1, 1
    stroke = (
        foot_centres(home + scale * actions).reshape(7, 3, 4, 3) - foot_centres(home)[0]
    )
    target, valid = ik_targets(stroke, home, scale)
    assert valid.shape == (7, 3, 4) and valid.dtype == torch.bool and valid.all()
    assert target.abs().max() <= 1
    torch.testing.assert_close(
        target, actions, atol=5e-6 if dtype == torch.float32 else 1e-12, rtol=0
    )


def test_zero_and_lateral_stroke():
    home, scale = config()
    stroke = torch.zeros(4, 3)
    target, valid = ik_targets(stroke, home, scale)
    assert valid.shape == (4,) and valid.all()
    assert torch.equal(target, torch.zeros_like(home))
    stroke[:, 1] = 0.01
    target, valid = ik_targets(stroke, home, scale)
    assert valid.all() and (target[::3] > 0).all()
    achieved = foot_centres(home + scale * target) - foot_centres(home)
    torch.testing.assert_close(achieved[0], stroke, atol=1e-6, rtol=0)


def test_reject_infeasible_legs_without_projecting_or_poisoning_neighbors():
    home, scale = config()
    stroke = torch.zeros(2, 4, 3)
    stroke[0, 0, 0] = 9
    stroke[0, 1, 1] = torch.nan
    stroke[0, 2, 2] = 0.10  # reachable in geometry, outside normalized knee range
    stroke[1, 0] = torch.tensor([0.1734, 0.06, 0.0]) - foot_centres(home)[0, 0]
    stroke[1, 1, 0] = torch.inf
    stroke[:, 3, 0] = 0.02
    target, valid = ik_targets(stroke, home, scale)
    assert valid.tolist() == [[False, False, False, True], [False, False, True, True]]
    assert torch.isfinite(target).all()
    assert target.reshape(2, 4, 3)[~valid].count_nonzero() == 0
    assert target[:, -3:].abs().sum(-1).min() > 0


def test_labels_do_not_propagate_gradients():
    home, scale = config()
    stroke = torch.full((2, 4, 3), 0.005, requires_grad=True)
    target, valid = ik_targets(stroke, home.requires_grad_(), scale.requires_grad_())
    assert valid.all() and not valid.requires_grad
    assert not target.requires_grad and target.grad_fn is None
