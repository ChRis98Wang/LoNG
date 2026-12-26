"""Read actual LoNG JSONL formats without network, PyTorch, or CUDA dependencies."""

import json
import os
from argparse import Namespace

import pytest

from scripts import monitor_long as board


def write_row(path, iteration, **values):
    with path.open("a") as f:
        f.write(json.dumps({"iteration": iteration, **values}) + "\n")


def config(directory, start, parts):
    (directory / f"settings_{start:07d}.json").write_text(
        json.dumps(
            {
                "train": {
                    "num_envs": 128,
                    "steps": 64,
                    "epochs": 5,
                    "minibatches": parts,
                    "iterations": 100,
                },
                "ppo": {"target_kl": 0.03},
            }
        )
    )


def test_legacy_configs_weighted_rates_and_missing_kl(tmp_path):
    path = tmp_path / "metrics.jsonl"
    config(tmp_path, 0, 4)
    config(tmp_path, 1, 16)
    common = {
        "samples": 8192,
        "collect_s": 1.5,
        "update_s": 0.5,
        "kl_stop": True,
        "optimizer_steps": 1,
    }
    write_row(
        path, 1, episodes=1, success_rate=1, zero_collision=1, toy_peak_n=30, **common
    )
    write_row(
        path, 2, episodes=9, success_rate=0, zero_collision=0, toy_peak_n=20, **common
    )
    report = board.Log(path).report(100, {"effective_epochs", "stop_kl"}, scope="all")
    assert report["summary"]["mixed"]
    s = report["summary"]
    assert s["episodes"] == 10 and s["success_rate"] == s["zero_collision"] == 0.1
    assert s["kl_stop"] == 1 and "stop_kl" not in s and s["stop_kl_n"] == 0
    assert [p["effective_epochs"] for p in report["points"]] == [0.25, 0.0625]
    assert s["target"] == 101 and s["toy_peak_n"] == 30 and s["samples_per_s"] == 4096
    assert s["coverage"] == (0.25 + 0.0625) / 2 and s["accepted_sps"] == 640
    json.dumps(report, allow_nan=False)


def test_partial_corrupt_rewind_rotation_and_metrics(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = board.Log(path)
    path.write_bytes(b'invalid\n{"iteration":1')
    assert not log.report(100, set())["points"]
    with path.open("ab") as f:
        f.write(b',"stop_kl":0.12}\n')
    write_row(path, 2, stop_kl=0.27)
    write_row(path, 2, stop_kl=None, episodes=0, profile_env_ms=500)
    info = log.report(100, {"stop_kl"})
    assert info["bad"] == 1 and len(info["points"]) == 2
    assert (
        info["summary"]["stop_kl"] == 0.12 and info["summary"]["profile_env_ms"] == 500
    )
    assert "success_rate" not in info["summary"]
    path.rename(tmp_path / "old")
    write_row(path, 110, episodes=4)
    assert log.report(100, set())["summary"]["begin"] == 110


def test_history_binning_and_mixed_timing(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for i in range(1, 1002):
        write_row(
            path,
            i,
            samples=100,
            accepted_samples=200,
            collect_s=1,
            update_s=1 if i % 2 else 2,
        )
    log = board.Log(path)
    all_rows = log.report(0, {"coverage"})
    assert len(all_rows["points"]) <= 360 and all_rows["summary"]["rows"] == 1001
    s = log.report(100, {"accepted_sps"})["summary"]
    assert s["coverage"] == 1 and s["accepted_sps"] == 80 and s["samples_per_s"] == 40
    assert s["begin"] == 902


def test_index_gpu_binding_and_unknown_paths(tmp_path, monkeypatch):
    a, b = tmp_path / "live", tmp_path / "archive"
    for d in (a, b):
        d.mkdir()
        write_row(d / "metrics.jsonl", 1, episodes=2)
    os.utime(b / "metrics.jsonl", (0, 0))
    monkeypatch.setattr(
        board.subprocess,
        "check_output",
        lambda *a, **kw: "0, 4194, 24576, 40\n2, 4272, 24576, N/A\n",
    )
    app = board.Dashboard(
        Namespace(
            root=[tmp_path],
            run=[("0", "Task FMN", a)],
            active_seconds=120,
            target_gib=20,
        )
    )
    info = app.index()
    assert info["gpus"]["0"]["used"] == 4194 and info["gpus"]["2"]["util"] is None
    assert [r["live"] for r in info["runs"]] == [True, False]
    assert info["runs"][0]["gpu"] == "0" and info["runs"][1]["gpu"] is None
    with pytest.raises(ValueError):
        app.data({"id": ["../secret"]})
    assert app.data({"id": ["0"]})["summary"]["episodes"] == 2


@pytest.mark.parametrize(
    "first,last,old,stops,samples",
    [(4330, 4429, 71, 29, 1531904), (4436, 4535, 75, 19, 1433600)],
)
def test_512_resume_does_not_mix_old_rollouts(
    tmp_path, first, last, old, stops, samples
):
    path = tmp_path / "metrics.jsonl"
    config(tmp_path, 0, 4)
    for it in range(first, first + old):
        write_row(
            path,
            it,
            samples=8192,
            optimizer_steps=1,
            kl_stop=True,
            collect_s=1.3,
            update_s=0.2,
            episodes=12,
            zero_collision=1.0,
        )
    log = board.Log(path)
    assert log.report(100, set())["summary"]["rows"] == old
    config(tmp_path, first + old - 1, 4)
    for it in range(first + old, last + 1):
        i = it - first - old
        stop = i < stops
        extra = {"profile_env_ms": 1800} if i < 2 else {}
        write_row(
            path,
            it,
            samples=32768,
            num_envs=512,
            steps=64,
            epochs=3,
            minibatches=4,
            lr=2e-5,
            optimizer_steps=1 if stop else 12,
            kl_stop=stop,
            episodes=1,
            zero_collision=0.0,
            stop_kl=(4 if i == 0 else 0.04) if stop else None,
            collect_s=2 if i < 2 else 1.5,
            update_s=1,
            **extra,
        )
    s = log.report(100, {"iteration", "stop_kl"})["summary"]
    assert s["excluded_rows"] == old and s["rows"] == 100 - old
    assert s["begin"] == first + old and s["stop_kl_n"] == stops
    assert s["kl_stop"] == pytest.approx(stops / (100 - old))
    assert s["single_step_rate"] == s["kl_stop"]
    assert s["stop_kl_median"] == 0.04 and s["stop_kl_max"] == 4
    assert s["profile_collect_ms"] == 2000 and s["profile_env_ms_n"] == 2
    assert s["samples"] == (100 - old) * 32768 and s["zero_collision"] == 0
    all_s = log.report(100, set(), scope="all")["summary"]
    assert all_s["samples"] == samples and all_s["mixed"]
    assert all_s["current_begin"] == first + old and all_s["rows"] == 100


def test_split_on_settings_or_inline_changes_and_undo_rewind(tmp_path):
    path = tmp_path / "metrics.jsonl"
    config(tmp_path, 0, 4)
    config(tmp_path, 2, 4)
    for it in range(1, 5):
        write_row(path, it, samples=8192, lr=1e-4, level=it)
    log = board.Log(path)
    assert log.report(0, set())["summary"]["begin"] == 3
    write_row(path, 5, samples=8192, lr=2e-5)
    assert log.report(0, set())["summary"]["begin"] == 5
    write_row(path, 4, samples=8192, lr=1e-4)
    s = log.report(0, set())["summary"]
    assert s["begin"] == 3 and s["rows"] == 2
    with pytest.raises(ValueError):
        log.report(100, set(), scope="bogus")


def test_monitor_offers_clipboard_and_manual_copy_only():
    html = board.PAGE.read_text(encoding="utf-8")
    assert 'id="copySummary"' in html and 'id="copyTable"' in html
    assert "navigator.clipboard.writeText" in html
    assert 'id="copyContent"' in html and "box.select()" in html
    assert not any(
        token in html
        for token in ("download", "exportFile(", "createObjectURL", "new Blob(")
    )
