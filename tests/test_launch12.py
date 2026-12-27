"""Validate the six-worker plan without launching a worker or a dashboard."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from scripts import train_fresh12 as launcher


@pytest.fixture(autouse=True)
def processes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    spawn = Mock(
        side_effect=[
            Mock(pid=100 + i, poll=Mock(return_value=None), wait=Mock(return_value=0))
            for i in range(5)
        ]
    )
    foreground = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher.subprocess, "run", foreground)
    return spawn, foreground


def arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_preview_both_hosts(tmp_path, capsys, processes):
    expected = {
        "4004": {"0": "spatial", "2": "risk"},
        "2101": {"1": "probability", "3": "clearance", "4": "swing", "5": "locked"},
    }
    for host, mapping in expected.items():
        assert launcher.main([host]) == 0
        output = capsys.readouterr().out.splitlines()
        assert output[0].startswith("PREVIEW")
        assert len(output) == 1 + len(mapping)
        for line, (gpu, name) in zip(output[1:], mapping.items(), strict=True):
            cmd = shlex.split(line)
            assert f"CUDA_VISIBLE_DEVICES={gpu}" in cmd
            assert cmd[2:6] == [sys.executable, "-u", "-m", "long_t1.isaac.toy_train"]
            assert "--fresh-course" in cmd and "--resume" not in cmd
            assert "--toy-transfer" not in cmd
            assert (
                Path(arg(cmd, "--out"))
                == launcher.ROOT / "runs" / "fresh13" / host / name
            )
            for key, value in {
                "device": "cuda:0",
                "num-envs": "256",
                "steps": "64",
                "iterations": "50000",
                "epochs": "3",
                "minibatches": "4",
                "lr": "2e-5",
                "seed": "2026",
                "layout-seed": "2026",
            }.items():
                assert arg(cmd, "--" + key) == value
            locked = name in ("spatial", "locked")
            if name == "risk":
                assert "--foothold-method" not in cmd
            else:
                assert arg(cmd, "--foothold-method") == (
                    "clearance" if locked else name
                )
            assert cmd.count("--train-odom") == 1 and "--no-train-odom" not in cmd
            assert arg(cmd, "--odom-gain") == "0"
            assert ("--spatial-ttl-s" in cmd) == (name == "spatial")
            if name == "spatial":
                assert arg(cmd, "--spatial-ttl-s") == "8"
            assert (
                ("--foothold-control" in cmd) == ("--rear-clean-min" in cmd) == locked
            )
            if locked:
                assert arg(cmd, "--foothold-control") == name
                assert arg(cmd, "--rear-clean-min") == "0.20"
    assert not list(tmp_path.iterdir())
    for process in processes:
        process.assert_not_called()


def test_background_jobs_and_smoke_isolation(tmp_path, processes, capsys, monkeypatch):
    monkeypatch.setattr(launcher, "verify_smoke", lambda job: True)
    spawn, foreground = processes
    launcher.main(
        [
            "2101",
            "--launch",
            "--smoke",
            "--monitor",
            "--num-envs",
            "128",
            "--port",
            "16022",
            "--root",
            "new runs",
        ]
    )
    foreground.assert_not_called()
    assert spawn.call_count == 5
    config = capsys.readouterr().out
    root = tmp_path / "new runs" / "smoke" / "2101"
    assert not (tmp_path / "new runs" / "2101").exists()
    board = spawn.call_args.args[0]
    assert board.count("--run") == 4 and arg(board, "--port") == "16022"
    for i, (gpu, name) in enumerate(
        zip(
            ("1", "3", "4", "5"),
            ("probability", "clearance", "swing", "locked"),
            strict=True,
        )
    ):
        call = spawn.call_args_list[i]
        cmd, kw = call.args[0], call.kwargs
        assert "--smoke" in cmd and arg(cmd, "--num-envs") == "128"
        assert cmd.count("--train-odom") == 1 and arg(cmd, "--odom-gain") == "0"
        assert kw["cwd"] == launcher.ROOT and kw["start_new_session"]
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == gpu
        assert kw["stderr"] == subprocess.STDOUT
        assert Path(kw["stdout"].name) == root / f"{name}.log"
        out = root / name
        assert arg(cmd, "--out") == str(out) and not list(out.iterdir())
        assert board[board.index(str(out)) - 2] == gpu
        assert f"PID {100 + i} " in config


def test_monitor_only_is_read_only(tmp_path, processes):
    spawn, foreground = processes
    assert launcher.main(["4004", "--root", "absent", "--monitor"]) == 0
    spawn.assert_not_called()
    cmd = foreground.call_args.args[0]
    assert cmd[:3] == [
        sys.executable,
        "-u",
        str(launcher.ROOT / "scripts" / "monitor_long.py"),
    ]
    assert arg(cmd, "--port") == "16011" and cmd.count("--run") == 2
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("existing", ["risk", "risk.log", "monitor-16011.log"])
def test_collision_prevents_any_spawn(tmp_path, processes, existing):
    dest = tmp_path / "4004" / existing
    dest.parent.mkdir()
    if dest.suffix:
        dest.write_text("keep")
    else:
        dest.mkdir()
    with pytest.raises(SystemExit) as exc:
        launcher.main(["4004", "--root", ".", "--launch", "--monitor"])
    assert exc.value.code == 1
    assert not (dest.parent / "spatial").exists()
    assert dest.is_dir() or dest.read_text() == "keep"
    processes[0].assert_not_called()


def test_immediate_failure_leaves_other_jobs_alone(processes, capsys):
    spawn, _ = processes
    first = Mock(pid=101, poll=Mock(return_value=None))
    spawn.side_effect = [first, Mock(pid=102, poll=Mock(return_value=2))]
    with pytest.raises(SystemExit):
        launcher.main(["2101", "--root", ".", "--launch"])
    assert spawn.call_count == 2 and "already exited" in capsys.readouterr().err
    first.terminate.assert_not_called()
    first.kill.assert_not_called()


@pytest.mark.parametrize(
    "flags", [["--resume", "old.pt"], ["--num-envs", "1"], ["--port", "0"]]
)
def test_invalid_arguments_never_launch(processes, flags):
    with pytest.raises(SystemExit) as exc:
        launcher.main(["4004", "--launch", *flags])
    assert exc.value.code == 2
    processes[0].assert_not_called()


def test_launch_smoke_waits_for_missing_metrics(processes, tmp_path):
    with pytest.raises(SystemExit) as exc:
        launcher.main(["4004", "--root", str(tmp_path), "--launch", "--smoke"])
    assert exc.value.code == 1
    assert processes[0].call_count == 2


def test_verify_fresh_smoke(tmp_path):
    path = tmp_path / "metrics.jsonl"
    job = launcher.Job(["--fresh-course"], tmp_path / "smoke.log", "0", tmp_path)
    rows = [
        {
            "iteration": i,
            "stage": "toys",
            "toy_count": 4,
            "random_shapes": True,
            "accepted_samples": 512,
            "geometry_loss_coefficient": 0.5,
            "odo_updates": i // 2,
            "odo_gain": 0,
            **({"odo_loss": 0.3, "odo_grad": 1.1} if i == 2 else {}),
        }
        for i in range(1, 4)
    ]

    def write(values):
        path.write_text("".join(json.dumps(row) + "\n" for row in values))
        return launcher.verify_smoke(job)

    assert not write(rows)
    path_ckpt = tmp_path / "latest.pt"
    path_ckpt.write_bytes(b"test")
    assert not write(rows)
    ckpt = {
        "iteration": 3,
        "config": {"gru_odom": {"joint": True, "gain": 0.0}},
        "gru_odom": {
            "model": {"weight": torch.ones(3)},
            "optimizer": {"state": {1: {}}},
            "updates": 1,
        },
    }
    torch.save(ckpt, path_ckpt)
    assert write(rows)
    assert not write(rows[:2])
    assert not write([rows[0], dict(rows[1], odo_grad=float("nan")), rows[2]])
    assert not write([dict(rows[0], odo_gain=1), *rows[1:]])
    for bad in (
        {"stage": "walk"},
        {"toy_count": 0},
        {"random_shapes": False},
        {"accepted_samples": 0},
        {"geometry_loss_coefficient": 0},
        {"odo_gain": 1},
        {"odo_updates": 0},
    ):
        assert not write(rows[:-1] + [dict(rows[-1], **bad)])
    for bad in (
        {"optimizer": {"state": {}}},
        {"model": {"weight": torch.tensor(float("nan"))}},
        {"updates": 0},
        {"model": {}},
    ):
        torch.save(dict(ckpt, gru_odom=dict(ckpt["gru_odom"], **bad)), path_ckpt)
        assert not write(rows)
    del ckpt["gru_odom"]
    torch.save(ckpt, path_ckpt)
    assert not write(rows)
