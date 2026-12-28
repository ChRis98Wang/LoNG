"""Actor map input tests using the same leg and lattice order as LoNG."""

import pytest
import torch

from long_t1.k_map import MAP_DIM, map_context, mirror_context
from long_t1.placement import Lattice


def test_unknown_floor_age_and_small_obstacle():
    samples = torch.zeros(4, 4, 25, 2)
    samples[0, :, :, 0] = 1  # masked stale heights cannot assert a hazard
    samples[0, 0, 3, 1] = torch.nan
    samples[0, 1, 3] = torch.tensor([torch.nan, 1.0])
    samples[1, :, :, 1] = 1
    samples[2, :, :, 1] = 0.5
    samples[3, :, 18] = torch.tensor([0.025, 0.25])
    result = map_context(samples)
    assert result.shape == (4, 4, MAP_DIM)
    assert torch.isfinite(result).all()
    assert (result[0, :, :5] == 0.5).all() and not result[0, :, 5:].any()
    assert not result[1, :, :5].any() and (result[1, :, 5:] == 1).all()
    assert (result[2, :, 5:] == 0.5).all()
    # One old but still live observation in a forward-left diagonal cell.
    # Each of its two half-planes has ten candidates.
    assert result[3, 0].tolist() == pytest.approx(
        [0.5, 1, 0.5, 1, 0.5, 0, 0.025, 0, 0.025, 0]
    )


def test_candidate_axes_agree_with_physical_lattice():
    offsets = Lattice().offsets
    # Center, then distinct cardinal offsets in heading-local meters.
    xy = torch.tensor([[0, 0], [0.03, 0], [-0.06, 0], [0, 0.06], [0, -0.03]])
    index = torch.cdist(xy, offsets).argmin(-1)
    torch.testing.assert_close(offsets[index], xy)
    grid = torch.zeros(5, 4, 25, 2)
    grid[..., 1] = 1
    grid[torch.arange(5), 2, index, 0] = 0.04
    context = map_context(grid)
    torch.testing.assert_close(context[:, 2, :5], torch.eye(5))
    assert not context[:, (0, 1, 3), :5].any()


def test_mirror_swaps_legs_and_lateral_evidence_and_is_an_involution():
    grid = torch.rand(3, 2, 4, 25, 2, generator=torch.Generator().manual_seed(42))
    grid[..., 0] *= 0.022
    reflected = grid[:, :, [1, 0, 3, 2]].unflatten(-2, (5, 5)).flip(-2).flatten(-3, -2)
    ctx = map_context(grid)
    mirrored = mirror_context(ctx)
    torch.testing.assert_close(mirrored, map_context(reflected))
    torch.testing.assert_close(mirror_context(mirrored), ctx, atol=0, rtol=0)
    assert mirrored[0, 0, 3, 8] == ctx[0, 0, 2, 9]


def test_lateral_gradient_does_not_mix_feet_or_expired_cells():
    samples = torch.zeros(1, 4, 25, 2)
    samples[..., 1] = 1.0
    samples[0, 0, 13, 0] = 0.018  # +Y
    samples[0, 0, 11, 0] = 0.019  # -Y
    samples[0, 0, 14] = torch.tensor([0.024, 0.0])
    samples.requires_grad_()
    ctx = map_context(samples)
    (ctx[0, 0, 3] - ctx[0, 0, 4]).backward()
    grad = samples.grad[..., 0]
    assert grad[0, 0, 13] == 50 and grad[0, 0, 11] == -50
    assert torch.count_nonzero(grad) == 2


def test_map_opset18_dynamic_batch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class Features(torch.nn.Module):
        def forward(self, grid):
            ctx = map_context(grid)
            return ctx, mirror_context(ctx)

    module = Features()
    path = tmp_path / "k_context.onnx"
    torch.onnx.export(
        module, (torch.zeros(1, 4, 25, 2),), str(path), opset_version=18, dynamo=False,
        input_names=["grid"], output_names=["ctx", "mirror"],
        dynamic_axes={k: {0: "batch"} for k in ("grid", "ctx", "mirror")},
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    grid = torch.rand(3, 4, 25, 2, generator=torch.Generator().manual_seed(42))
    grid[..., 0] *= 0.03
    grid[0, :, :, 1] = 0
    arrays = session.run(None, {"grid": grid.numpy()})
    for actual, expected in zip(arrays, module(grid), strict=True):
        torch.testing.assert_close(torch.from_numpy(actual), expected)
