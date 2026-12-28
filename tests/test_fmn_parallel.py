"""The distributed FMN update must match one minibatch of complete lanes."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from long_t1 import fmn_supervision as fmn
from long_t1.fmn_odom import FmnOdomGRU
from long_t1.odom_runtime import FMN_SCHEMA, OdomRuntime


def _lanes(rank):
    # Each worker has one train lane and one reserved trajectory. Rank 1
    # resets more often in both. Its holdout has no valid 8-second interval.
    ticks = torch.arange(fmn.STEPS)[:, None]
    reset = torch.zeros(fmn.STEPS, 2, dtype=torch.bool)
    reset[0] = True
    if rank:
        reset[1::2, 0] = True
        reset[240, 1] = True
    generator = torch.Generator().manual_seed(123 + rank)
    x = torch.randn(fmn.STEPS, 2, 47, generator=generator)
    target = torch.zeros(fmn.STEPS, 2, 3)
    target[..., 0] = 0.001 if rank == 0 else -0.006
    target[reset] = 0
    age = ticks - (ticks * reset).cummax(0).values
    anchor = -age[..., None] * target
    base = target.clone()
    base[:, 1, 0] += (rank + 1) * 0.002
    base[:, 1, 2] = rank * 0.003
    base[reset] = 0
    return x, base, target, anchor, reset


def _run(chunk):
    torch.manual_seed(548)
    rt = OdomRuntime(FmnOdomGRU(), chunk[0].size(1), 0, FMN_SCHEMA)
    rt.defer_shadow = True
    s = fmn.FmnSupervisor(rt)
    s.split = s.n // 2
    s.first.zero_()
    s.start = start = rt.hidden.detach().clone().requires_grad_()
    features = chunk[0].requires_grad_()
    s.samples = list(zip(*chunk, strict=True))
    metrics = s.update()
    assert features.grad is None and start.grad is None
    assert not rt.hidden.requires_grad
    return metrics, rt.model.state_dict(), rt.hidden


def _worker(rank, tmp_path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "group").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # One minibatch has no transitions anywhere, another has none on
        # rank 0. Both ranks must still join the same gradient collectives.
        reset = torch.ones(6, 4, dtype=torch.bool)
        reset[1:, 1] = rank == 0
        reset[1:, 2] = False
        reset[1:, 3] = False
        weights = fmn._transition_weights(reset, torch.arange(4), 4, 2)
        assert [w.item() for w in weights] == [0.0, 2.0 * rank, 1.0, 1.0]
        result = _run(_lanes(rank))
        torch.save(result, tmp_path / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="PyTorch Gloo required",
)
def test_global_fmn_gradients_and_weighted_validation(tmp_path, monkeypatch):
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)
    # Reference: concatenate the training columns first, then holdouts. Match
    # optimizer step count, using the unmodified single-worker loss.
    rates = [fmn.scheduled_lr(step) for step in range(fmn.EPOCHS)]
    monkeypatch.setattr(fmn, "BATCHES", 1)
    monkeypatch.setattr(fmn, "scheduled_lr", rates.__getitem__)
    chunk = tuple(
        torch.cat((a, b), 1)[:, [0, 2, 1, 3]]
        for a, b in zip(_lanes(0), _lanes(1), strict=True)
    )
    expected, params, hidden = _run(chunk)
    assert expected["odo_steps"] == 512 and expected["odo_optimizer_steps"] == 4
    assert expected["odo_n_400"] == 112 and expected["odo_holdout_envs"] == 2
    assert expected["odo_grad"] > 3.0  # Exercise global clipping.
    for rank in range(2):
        metrics, actual, local = torch.load(tmp_path / f"{rank}.pt", weights_only=True)
        assert metrics == pytest.approx(expected, abs=1e-6, rel=1e-4)
        torch.testing.assert_close(actual, params, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            local, hidden[:, [rank, rank + 2]], atol=1e-5, rtol=1e-4
        )
