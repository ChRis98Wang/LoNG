"""Real two-process CPU collectives with frozen model rollouts and synthetic contacts."""

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_precision_warmup import Impacts, setup_pair

from long_t1.isaac import precision_warmup as warm


def _trial(rank, out, stage, case, patch):
    torch.manual_seed(53)
    cfg, controller, model = setup_pair(stage)
    cfg["train"].update(steps=8, iterations=2, seed=17 + rank)
    if case == "mismatch":
        cfg["isaac"]["layout_seed"] += rank
    env = Impacts()
    task = SimpleNamespace(
        scene_name="toy_l0_4",
        mixed=False,
        layouts=SimpleNamespace(holdout=warm.warmup_holdout(2, "cpu")),
        camera=SimpleNamespace(),
        odom=None,
    )
    env.env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(state=task))
    )
    env.reset = env.observation
    env.curriculum = None
    patch.setattr(
        warm,
        "attach_odom",
        lambda *args: SimpleNamespace(model=torch.nn.Identity(), gain=0.25),
    )
    sample = warm.rollout
    update = warm.Supervision.update

    def rollout(*args):
        if rank and case == "rollout":
            raise RuntimeError("rollout failure")
        data, obs, state, rows = sample(*args)
        if rank:
            rows.append({"env": 1})
            if stage == "geometry":
                # Only rank 1's validation lane has unsafe candidates.
                data["geometry"][:, 0, ..., 1] = -0.01
        elif stage == "predict":
            # Only rank 1 has any valid training labels.
            data["event"][:, 1] = -1
        return data, obs, state, rows

    def supervise(fit, data, iteration):
        assert rank == 0
        assert fit.val.tolist() == [0, 2] and fit.train.tolist() == [1, 3]
        assert data["y"].shape[:2] == (8, 4)
        return update(fit, data, iteration)

    def record(*args, **kwargs):
        assert rank == 0

    def save(path, *args, **kwargs):
        assert rank == 0
        if case == "checkpoint":
            raise RuntimeError("checkpoint failure")
        path.touch()

    patch.setattr(warm, "rollout", rollout)
    patch.setattr(warm.Supervision, "update", supervise)
    patch.setattr(warm, "record_run", record)
    patch.setattr(warm, "save", save)
    if case == "pass":
        patch.setattr(warm.Supervision, "passed", property(lambda self: True))

    def run():
        # Workers get no writable path. They must never touch output files.
        destination = out if rank == 0 else out / "no-worker-output"
        warm.warmup(env, cfg, model, controller, destination, {})

    if case == "mismatch":
        with pytest.raises(ValueError, match="layout seeds"):
            run()
    elif case in ("checkpoint", "rollout"):
        with pytest.raises(RuntimeError, match=case):
            run()
    elif case == "exhausted":
        with pytest.raises(SystemExit, match="exhausted"):
            run()
        assert env.tick == 16
        assert not (out / "passed.pt").exists()
    else:
        run()
        assert env.tick == 8  # Both ranks stopped immediately after rank 0 published.
        rows = [json.loads(s) for s in (out / "metrics.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["warmup_passed"] == 1
        row = rows[0]
        assert row["num_envs"] == row["global_num_envs"] == 4
        assert row["world_size"] == row["num_envs_per_rank"] == 2
        assert row["samples"] == 32 and row["warmup_holdout_envs"] == 2
        assert row["episodes"] == 1
        assert json.loads((out / "episodes.jsonl").read_text())["env"] == 3
        assert (out / "passed.pt").exists()
        if stage == "geometry":
            assert row["warmup_geometry_positive"] == 800
            assert row["warmup_geometry_negative"] == 800
        else:
            assert row["warmup_event_train_count"] == 4
            assert int(model.placement.support.sum()) == (4 if rank == 0 else 0)


def _worker(rank, tmp):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(tmp / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        for stage, case in [
            ("geometry", "pass"),
            ("predict", "pass"),
            ("geometry", "exhausted"),
            ("geometry", "mismatch"),
            ("geometry", "rollout"),
            ("predict", "checkpoint"),
        ]:
            out = tmp / f"{stage}-{case}"
            if rank == 0:
                out.mkdir()
            with pytest.MonkeyPatch.context() as patch:
                _trial(rank, out, stage, case, patch)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_warmup_parallel(tmp_path):
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)
