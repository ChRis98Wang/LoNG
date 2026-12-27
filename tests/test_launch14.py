"""Mixed14 launch and verification without CUDA, background workers or Isaac Lab."""

import json
import shlex
import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from long_t1.odom_runtime import SCHEMA
from scripts import train_mixed14 as launch


def source(folder, name, it=900, profile="fresh12"):
    cfg = {
        "actor_schema": "t1-odo-z-v1",
        "toy_outcome_schema": "settled-v1",
        "backend": "isaaclab",
        "toy": {
            "curriculum": {"staged": True, "profile": profile},
            "scene": {"name": "curriculum", "random_shapes": True},
        },
        "train": {"steps": 64, "num_envs": 256},
        "gru_odom": {"joint": True, "gain": 0, "schema": SCHEMA},
    }
    if name in {"spatial", "locked"}:
        cfg.update(foothold_control=name, placement={"method": "clearance"})
    elif name != "risk":
        cfg["placement"] = {"method": name}
    ckpt = {
        "iteration": it,
        "config": cfg,
        "curriculum": {"stage_episodes": 1200, "level": 12},
        "model": {"head": torch.zeros(1)},
        "optimizer": {"state": {0: {}}},
        "gru_odom": {
            "model": {"head": torch.zeros(1)},
            "optimizer": {"state": {0: {}}},
            "updates": it // 2,
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, folder / "latest.pt")
    return ckpt


@pytest.fixture
def hosts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spawn = Mock(
        side_effect=lambda *a, **k: Mock(
            pid=330, poll=Mock(return_value=None), wait=Mock(return_value=0)
        )
    )
    foreground = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    monkeypatch.setattr(launch.subprocess, "run", foreground)
    return spawn, foreground


def arg(cmd, key):
    return cmd[cmd.index(key) + 1]


def test_preview_defaults(hosts, capsys):
    for host, expected in {
        "4004": [("0", "spatial"), ("2", "risk")],
        "2101": [
            ("1", "probability"),
            ("3", "clearance"),
            ("4", "swing"),
            ("5", "locked"),
        ],
    }.items():
        assert launch.main([host]) == 0
        lines = capsys.readouterr().out.splitlines()[1:]
        for line, (gpu, name) in zip(lines, expected, strict=True):
            cmd = shlex.split(line)
            assert f"CUDA_VISIBLE_DEVICES={gpu}" in cmd
            assert "--mixed-course" in cmd and "--fresh-course" not in cmd
            assert "--num-envs" not in cmd and "--train-odom" not in cmd
            assert arg(cmd, "--iterations") == "50000"
            assert arg(cmd, "--device") == "cuda:0"
            assert (
                Path(arg(cmd, "--resume"))
                == launch.ROOT / "runs" / "fresh13" / host / name / "latest.pt"
            )
            assert (
                Path(arg(cmd, "--out"))
                == launch.ROOT / "runs" / "mixed14" / host / name
            )
    for proc in hosts:
        proc.assert_not_called()


def test_check_and_launch_subset_and_monitor(hosts, tmp_path):
    spawn, _ = hosts
    src = tmp_path / "source dir" / "2101" / "locked"
    source(src, "locked")
    args = [
        "2101",
        "--jobs",
        "locked",
        "--source-root",
        "source dir",
        "--root",
        "new dir",
        "--num-envs",
        "128",
    ]
    name = src / "latest.pt"
    snapshot = name.read_bytes()
    assert launch.main([*args, "--check"]) == 0
    assert not (tmp_path / "new dir").exists()
    spawn.assert_not_called()
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        monitor = [*args, "--monitor", "--port", str(port.getsockname()[1]), "--launch"]
        with pytest.raises(SystemExit):
            launch.main(monitor)
        spawn.assert_not_called()
        assert not (tmp_path / "new dir").exists()
    assert launch.main(monitor) == 0
    assert spawn.call_count == 2
    cmd = spawn.call_args_list[0].args[0]
    assert arg(cmd, "--num-envs") == "128" and "--smoke" not in cmd
    assert spawn.call_args_list[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "5"
    out = tmp_path / "new dir" / "2101" / "locked"
    assert Path(arg(cmd, "--out")) == out and out.is_dir()
    board = spawn.call_args_list[1].args[0]
    assert board.count("--run") == 1 and str(out) in board
    assert name.read_bytes() == snapshot
    with pytest.raises(SystemExit):
        launch.main(monitor)
    assert spawn.call_count == 2


def test_read_only_monitor(hosts, tmp_path):
    spawn, foreground = hosts
    assert launch.main(["4004", "--monitor", "--root", "no directory"]) == 0
    spawn.assert_not_called()
    cmd = foreground.call_args.args[0]
    assert cmd.count("--run") == 2 and arg(cmd, "--port") == "16012"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad",
    ["missing", "corrupt", "wrong", "gru", "gain", "smoke", "finished", "existing"],
)
def test_no_partial_launch(hosts, tmp_path, bad):
    src = tmp_path / "prior" / "4004"
    source(src / "spatial", "spatial")
    save = src / "risk" / "latest.pt"
    ckpt = source(src / "risk", "swing" if bad == "wrong" else "risk")
    if bad == "missing":
        save.unlink()
    elif bad == "corrupt":
        save.write_bytes(b"invalid")
    elif bad == "existing":
        (tmp_path / "production" / "4004" / "risk").mkdir(parents=True)
    else:
        if bad == "gru":
            del ckpt["gru_odom"]
        if bad == "gain":
            ckpt["config"]["gru_odom"]["gain"] = 0.2
        if bad == "smoke":
            ckpt["config"]["fresh_smoke"] = True
        if bad == "finished":
            ckpt["iteration"] = 50000
        torch.save(ckpt, save)
    with pytest.raises(SystemExit) as error:
        launch.main(
            ["4004", "--launch", "--source-root", "prior", "--root", "production"]
        )
    assert error.value.code == 1
    assert not (tmp_path / "production" / "4004" / "spatial").exists()
    hosts[0].assert_not_called()


def test_smoke_waits_for_all_and_reloads_checkpoint(hosts, tmp_path):
    src = tmp_path / "prior" / "4004"
    pre = []
    workers = []

    def worker(cmd, **kwargs):
        out = Path(arg(cmd, "--out"))
        assert out == tmp_path / "prod" / "smoke" / "4004" / out.name
        assert "--smoke" in cmd
        source(out, out.name, it=903, profile="mixed14")
        rows = [
            {
                "iteration": 900 + i,
                "mixed_course": 1,
                "active_toy": 0.2,
                "geometry_loss_coefficient": 0.5,
                "accepted_samples": 1024,
                "odo_updates": 450 + i // 2,
                "odo_gain": 0,
                **({"odo_loss": 0.1, "odo_grad": 0.3} if i == 2 else {}),
            }
            for i in (1, 2, 3)
        ]
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        pre.append((out, rows))
        w = Mock(pid=44, wait=Mock(return_value=0))
        workers.append(w)
        return w

    for name in ("spatial", "risk"):
        source(src / name, name)
    hosts[0].side_effect = worker
    assert (
        launch.main(
            ["4004", "--source-root", "prior", "--root", "prod", "--launch", "--smoke"]
        )
        == 0
    )
    assert not (tmp_path / "prod" / "4004").exists()
    assert len(workers) == 2
    for w in workers:
        w.wait.assert_called_once()
    folder, rows = pre[0]
    with pytest.raises(ValueError):
        launch.verify_smoke(folder, (900, 451))
    for invalid in [
        {"mixed_course": 0},
        {"active_toy": 0},
        {"accepted_samples": 0},
        {"geometry_loss_coefficient": 0},
        {"iteration": 1},
        {"odo_gain": 2},
        {"odo_grad": float("nan")},
    ]:
        bad_rows = [rows[0], dict(rows[1], **invalid), rows[2]]
        (folder / "metrics.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in bad_rows)
        )
        with pytest.raises(ValueError):
            launch.verify_smoke(folder, (900, 450))


@pytest.mark.parametrize(
    "args",
    [
        ["--jobs", "swing"],
        ["--jobs", "risk", "risk"],
        ["--num-envs", "1"],
        ["--check", "--launch"],
        ["--launch", "--smoke", "--monitor"],
    ],
)
def test_invalid_flags(args, hosts):
    with pytest.raises(SystemExit) as exc:
        launch.main(["4004", *args])
    assert exc.value.code == 2
    hosts[0].assert_not_called()
