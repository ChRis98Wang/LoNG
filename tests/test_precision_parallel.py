"""A single global course, optimizer and writer, regardless of worker count."""

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from long_t1 import parallel
from long_t1.fmn_supervision import _reduce_validation
from long_t1.isaac import precision_train as cli
from long_t1.isaac.park_course import ParkCourse
from long_t1.isaac.park_fmn import ParkFMN, thresholds
from long_t1.isaac.precision_course import Readiness
from scripts import monitor_long


@pytest.mark.parametrize("ids", ["", "0", "0,00", "1,,3", "-1,1", "1,a"])
def test_invalid_gpu_list(ids):
    with pytest.raises(SystemExit):
        cli.parse(["--root", "run", "--gpus", ids])


def test_multi_stage_launcher(tmp_path, monkeypatch, capsys):
    args = [
        "--root",
        str(tmp_path),
        "--gpus",
        "1, 3",
        "--brake-drill",
        "--through",
        "predict",
        "--iterations",
        "3",
        "--num-envs",
        "512",
    ]
    calls = []
    monkeypatch.setattr(
        cli.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    cli.main(args + ["--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert "--brake-drill" in lines[0] and all(
        "--brake-drill" not in line for line in lines[1:]
    )
    assert not calls and len(lines) == 5 and not list(tmp_path.iterdir())
    assert all("CUDA_VISIBLE_DEVICES=1,3 " in line for line in lines)
    assert all("--nproc-per-node=2" in line for line in lines)
    with pytest.raises(SystemExit, match="did not pass"):
        cli.main(args)
    assert len(calls) == 1
    cmd, kw = calls.pop()
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "1,3"
    assert "--through" not in cmd and "--gpus" not in cmd and kw["check"]
    assert cmd[cmd.index("--num-envs") + 1] == "512"
    cli.main(args + ["--smoke"])
    assert [cmd[cmd.index("--stage") + 1] for cmd, _ in calls] == list(cli.STAGES[:-1])
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(SystemExit):
        cli.parse(args)


def test_monitor_keeps_world_and_local_sizes(tmp_path):
    log = tmp_path / "metrics.jsonl"
    row = {
        "iteration": 1,
        "world_size": 4,
        "num_envs": 2048,
        "num_envs_per_rank": 512,
        "samples": 131072,
        "steps": 64,
        "episodes": 0,
        "collect_s": 2.0,
        "update_s": 3.0,
    }
    log.write_text(json.dumps(row) + "\n")
    summary = monitor_long.Log(log).report(0, set())["summary"]
    assert summary["world_size"] == 4
    assert summary["num_envs"] == 2048 and summary["num_envs_per_rank"] == 512
    assert summary["samples"] == 131072


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=path, timeout=timedelta(seconds=40)
    )
    try:
        parallel.validate_workers({"envs": 256})
        with pytest.raises(ValueError):
            parallel.validate_workers({"envs": rank})
        p, q = [torch.nn.Parameter(torch.tensor([2.0])) for _ in range(2)]
        if rank:
            p.grad = torch.tensor([4.0])
        parallel.sync_gradients(iter((p, q)))
        assert p.grad.item() == 2.0 and q.grad is None
        assert parallel.gather_episodes([], 256, "cpu") == []
        x = torch.tensor([rank, 2 * rank])
        assert parallel.global_levels(x).tolist() == [0, 0, 1, 2]
        keys = (
            "reward",
            "candidate_overlap_fraction",
            "front_evidence_fraction",
            "rear_evidence_fraction",
            "precision_toy_frames",
        )
        local = torch.tensor(
            [1.0, 0.2, 0.0, 1.0, 2.0] if rank else [3.0, 1.0, 1.0, 0.0, 6.0]
        )
        result = parallel.rollout_summary(local, keys)
        torch.testing.assert_close(result, torch.tensor([2.0, 0.8, 0.75, 0.25, 8.0]))
        park = ParkCourse(torch.zeros(256, dtype=torch.long))
        # Neither rank has enough segments on its own. The same weighted
        # global report must arm (and reset) both workers on the same rollout.
        handover = ParkFMN(thresholds())
        park.phase = "brake"
        for _ in range(2):
            values = {}
            for h in (100, 400):
                values[f"odo_n_{h}"] = torch.tensor(3000.0 if rank else 1200.0)
                values[f"odo_base_xy_{h}_m"] = torch.tensor(0.05)
                values[f"odo_gru_xy_{h}_m"] = torch.tensor(0.01 if rank else 0.05)
                for method in ("base", "gru"):
                    values[f"odo_{method}_yaw_{h}_rad"] = torch.tensor(0.01)
            _reduce_validation(values)
            metrics = {k: v.item() for k, v in values.items()}
            assert metrics["odo_n_400"] == 4200
            handover.observe(park.phase, dict(metrics, odo_buffer_steps=0))
        rt = SimpleNamespace(replaces_step=True, gain=0.0, defer_shadow=True)
        supervisor = SimpleNamespace(runtime=rt, samples=[], start=None)
        cfg = {"gru_odom": {"gain": 0.0}}
        fake_env = SimpleNamespace(reset=lambda: rt.gain)
        assert handover.activate(park, supervisor, cfg, fake_env) == 1.0
        assert parallel.global_levels(torch.tensor([rt.gain])).tolist() == [1.0, 1.0]
        park.phase = "walk"
        gate = Readiness("park", False)
        course = SimpleNamespace(level=0, scene_name="toy_l0_4")
        for i, phase in enumerate(("walk", "walk", "brake", "brake", "full", "full")):
            assert park.phase == phase
            row = {
                "scene": "toy_empty_full",
                "goal_x_m": 3.27,
                "pose_ticks": 100,
                "longest_hold_s": 2.0,
                "moving_in_pose_ticks": 0,
                "park_phase": phase,
                "park_forward_m": 0.80,
                "park_forward_ok": True,
                "park_lateral_m": 0.02,
                "reason": "success",
                "reached": True,
                "settled": True,
                "zero_collision": True,
                "placement_moving_touchdowns": 0,
                "selected_tracked": 0,
                "selected_hits_2cm": 0,
                "rear_moving_touchdowns": 0,
                "rear_selected_clean_hits_2cm": 0,
            }
            rows = parallel.gather_episodes(
                [dict(row, env=j) for j in range(256)], 256, "cpu"
            )
            passed = False
            if rank == 0:
                assert [r["env"] for r in rows] == list(range(512))
                assert rows[-1]["rank"] == 1 and rows[-1]["local_env"] == 255
                metrics = {}
                formal = park.update(rows, metrics)
                passed = gate.update(
                    [] if metrics["precision_short_goal"] else formal, metrics
                )
                course.level = i
            else:
                assert not rows
            assert parallel.finish_iteration(passed, park, course) == (i == 5)
            assert course.level == i
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_one_course_across_workers(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "sync").as_uri(),), nprocs=2)


def test_mixed_old_and_empty_lanes_are_excluded():
    calls = []
    task = SimpleNamespace(
        curriculum=SimpleNamespace(scene_name="toy_l0_4"),
        record=lambda *args: calls.append(args),
    )
    row = {
        "reason": "success",
        "settled": True,
        "light_touch_ok": True,
        "precision_qualified": False,
    }
    parallel.record_mixed(
        task, [dict(row, scene=s) for s in ("toy_l0_4", "toy_l1_6", "toy_empty_full")]
    )
    assert calls == [("toy_l0_4", True, True, False)]
