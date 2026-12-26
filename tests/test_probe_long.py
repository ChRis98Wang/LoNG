"""Exercise the probe without a GPU or Isaac Lab."""

import json
from unittest.mock import Mock

import pytest

from scripts import probe_long as probe


def args(tmp_path):
    return [
        "--gpu",
        "2",
        "--resume",
        str(tmp_path / "latest.pt"),
        "--out",
        str(tmp_path / "probe"),
    ]


def test_plan(tmp_path, capsys):
    assert probe.main(args(tmp_path) + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("--steps 64") == 6 and "--num-envs 640" in out
    assert "--device cuda:0" in out and "--smoke" not in out
    assert not any(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        probe.options(args(tmp_path) + ["--envs", "128", "255"])


def test_limit_and_busy(tmp_path, monkeypatch):
    a = probe.options(args(tmp_path))
    monkeypatch.setattr(
        probe,
        "smi",
        Mock(side_effect=["GPU-x, 22000, 200", "", "GPU-x, 24000, 1000", "234"]),
    )
    assert probe.idle_gpu(a) == ("GPU-x", 22000 - 3072)
    with pytest.raises(RuntimeError, match="busy"):
        probe.idle_gpu(a)


def test_sweep_snapshots_once_and_stops(tmp_path, monkeypatch):
    a = args(tmp_path)
    source = tmp_path / "latest.pt"
    source.write_bytes(b"original")
    monkeypatch.setattr(probe, "idle_gpu", lambda _: ("GPU-test", 20480))

    def stage(cfg, n, uuid, limit):
        assert (cfg.out / "frozen.pt").read_bytes() == b"original"
        source.write_bytes(b"newer")
        return {"envs": n, "board_peak_mib": {128: 9000, 256: 15000}[n], "status": "ok"}

    monkeypatch.setattr(probe, "run_stage", stage)
    assert probe.main(a) == 0
    rows = (tmp_path / "probe/summary.jsonl").read_text().splitlines()
    assert len(rows) == 3 and json.loads(rows[-1])["expected_mib"] == 21000
    assert source.read_bytes() == b"newer"
    with pytest.raises(FileExistsError):
        probe.main(a)


def test_only_probe_is_stopped(tmp_path, monkeypatch):
    a = probe.options(args(tmp_path))
    a.out.mkdir()
    child = Mock(returncode=-15)
    child.poll.return_value = None
    popen = Mock(return_value=child)
    monkeypatch.setattr(probe.subprocess, "Popen", popen)
    monkeypatch.setattr(probe, "smi", lambda *_: "20500")
    row = probe.run_stage(a, 128, "GPU-test", 20480)
    assert row["status"] == "memory_limit" and row["board_peak_mib"] == 20500
    assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
    child.terminate.assert_called_once()


def test_metrics(tmp_path):
    a = probe.options(args(tmp_path) + ["--iterations", "3", "--warmup", "1"])
    path = tmp_path / "metrics.jsonl"
    rows = [
        {
            "samples": 8192,
            "collect_s": 1.5,
            "update_s": 0.5,
            "peak_cuda_mib": 4096,
            "optimizer_steps": k,
            "kl_stop": k < 12,
            "stop_kl": 0.08 if k < 12 else None,
        }
        for k in (3, 1, 12)
    ]
    rows[0].update(peak_cuda_mib=5000, collect_s=30)
    path.write_text("\n".join(map(json.dumps, rows)))
    stats = probe.summarize(path, a)
    assert stats["samples_per_s"] == 4096 and stats["peak_cuda_mib"] == 5000
    assert stats["effective_epochs"] == 6.5 / 4 and stats["stop_kl"] == 0.08
    assert stats["accepted_samples_per_s"] == 6656
    assert stats["single_step_rate"] == stats["kl_stop_rate"] == 0.5


def test_failures():
    assert probe.failure("CUDA out of memory", 1) == "oom"
    assert probe.failure("WARNING: EPA buffer overflow", 0) == "physics_overflow"
    assert probe.failure("RuntimeError in newton", 1) == "physics_error"
    assert probe.failure("newton_mjwarp\nValueError", 1) == "failed"


def test_shortlist_requires_coverage_and_ranks_fresh_samples():
    common = {
        "status": "ok",
        "coverage": 1,
        "effective_epochs": 1.3,
        "single_step_rate": 0,
        "target_kl": 0.03,
        "first_kl": 0,
        "limit_mib": 20480,
    }
    small = {
        **common,
        "envs": 256,
        "board_peak_mib": 10000,
        "covered_samples_per_s": 8100,
    }
    near = {
        **common,
        "envs": 640,
        "board_peak_mib": 19000,
        "covered_samples_per_s": 8000,
    }
    bad = {**near, "envs": 768, "coverage": 0.25, "covered_samples_per_s": 9999}
    assert probe.shortlist([bad])["candidate"] is None
    result = probe.shortlist([small, near, bad])
    assert result["candidate"] == 256 and result["near_budget"] == 640
