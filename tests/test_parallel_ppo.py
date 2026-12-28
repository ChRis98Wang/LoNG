"""CPU/Gloo equivalence tests on real recurrent Precision heads, no simulator."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_actor_head import Impacts, build

from long_t1.isaac import toy_train
from long_t1.isaac.mixed import WALK
from long_t1.ppo import update
from long_t1.train import collect


def _step(stage, rank=None, case=None):
    model, cfg = build("full", stage)
    env, snapshot = Impacts(), {}
    args, *_ = collect(
        env, model, model.initial_state(2), env.observation(), 8, "cpu",
        policy_snapshot=snapshot, scene_levels=torch.tensor([0, WALK]),
    )
    # Give the two ranks different advantage means, toy labels only on rank 0.
    args[5][:, 0, 0] += 2
    args[5][:, 1, 1] -= 3
    ppo = toy_train.build_ppo_config(cfg)
    if case == "reject":
        # Global KL crosses the threshold even though rank 0 sees KL = 0.
        args[3][:, 1] -= 0.5
        ppo = replace(ppo, epochs=2)
    elif case == "empty":
        args[0]["_toy_mask"].zero_()
        args[0]["_leg_targets"].fill_(-1)
        args[0]["_k_targets"].fill_(-1)
    elif case == "ratio":
        args[3][:, 1] = float("nan")
    elif case == "grad":
        args[5][:, 1] = float("inf")
    if rank is not None:
        lane = slice(rank, rank + 1)
        obs = {k: v[:, lane] for k, v in args[0].items()}
        args = [obs, *(v[:, lane] for v in args[1:])]
        snapshot["old_mean"] = snapshot["old_mean"][:, lane]
    optim = torch.optim.SGD(model.parameters(), lr=0.0 if case == "reject" else 0.01)
    stats = update(model, optim, *args, **snapshot, cfg=ppo)
    return model.state_dict(), stats


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    cases = [(stage, None) for stage in ("park", "place", "geometry", "memory", "predict", "field")]
    cases.extend([("field", "empty"), ("park", "reject")])
    references = [_step(stage, case=case) for stage, case in cases]
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        for (stage, case), (expected, metrics) in zip(cases, references, strict=True):
            params, stats = _step(stage, rank, case)
            # The outer trainer accounts for accepted samples exactly once.
            stats["accepted_samples"] *= 2
            assert stats == pytest.approx(metrics, rel=2e-4, abs=2e-5)
            torch.testing.assert_close(params, expected, rtol=2e-5, atol=1e-6)
            if case == "reject":
                assert stats["kl_stop"] and stats["optimizer_steps"] == 1
            if stage == "field":
                for key in ("geometry", "event", "lead"):
                    assert stats[f"{key}_optimizer_steps"] == int(case != "empty")
                if case is None:
                    assert stats["leg_supervised"] == 4 and stats["k_lead_valid"] == 10
        with pytest.raises(FloatingPointError, match="ratio"):
            _step("park", rank, "ratio")
        with pytest.raises(RuntimeError, match="non-finite"):
            _step("park", rank, "grad")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires a CPU process group")
def test_synchronous_ppo_matches_concatenated_rollout(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
