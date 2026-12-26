import os
import signal
import subprocess
import sys

import pytest

from scripts import train_placements as launcher


def test_dry_run_defaults_and_logical_devices(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,GPU-test")
    out = tmp_path / "runs"
    assert launcher.main(["--gpus", "1,0", "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    header, *lines = capsys.readouterr().out.splitlines()
    assert "no DDP" in header
    assert len(lines) == 4
    for i, method in enumerate(("probability", "clearance", "swing", "direct")):
        device = ("GPU-test", "4")[i % 2]
        assert lines[i].startswith(f"CUDA_VISIBLE_DEVICES={device} ")
        assert f"-u -m long_t1.isaac.toy_train --foothold-method {method} --scene curriculum" in lines[i]
        assert "--num-envs 128 --steps 64 --minibatches 4 --iterations 2000" in lines[i]
        assert "--seed 2026 --layout-seed 2026" in lines[i]
        assert f"--out {out / method} --device cuda:0" in lines[i]


@pytest.mark.parametrize(
    "mask,indices",
    [
        ("", "0"),
        ("-1", "0"),
        ("3,7", "2"),
        ("3,3", "0,1"),
        ("1,2", "0,0"),
        ("1,2", "0,,1"),
    ],
)
def test_invalid_gpu_selection(monkeypatch, mask, indices):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--gpus", indices, "--dry-run"])


@pytest.mark.parametrize("names", ["swing,swing", "direct,../bad", "unknown", "swing,"])
def test_invalid_methods(names):
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--methods", names, "--dry-run"])


def test_refuse_nonempty_before_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    existing = tmp_path / "direct" / "latest.pt"
    existing.parent.mkdir()
    existing.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--out", str(tmp_path)])
    assert not (tmp_path / "probability").exists()
    assert existing.read_bytes() == b"keep"


@pytest.mark.parametrize("indices", ["0", "0,1"])
def test_queue_one_job_per_device_and_keep_going_on_failure(monkeypatch, tmp_path, indices):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,2")
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    running = set()
    started = []

    class Process:
        def __init__(self, cmd, *, cwd, env, stdout, stderr, start_new_session):
            assert cwd == launcher.ROOT and start_new_session
            assert stderr == subprocess.STDOUT
            self.name = cmd[cmd.index("--foothold-method") + 1]
            self.device = env["CUDA_VISIBLE_DEVICES"]
            assert self.device not in running
            running.add(self.device)
            started.append((self.name, self.device))
            stdout.write(self.name)
            self.polls = 0

        def poll(self):
            self.polls += 1
            if self.name == "probability" and self.polls < 4:
                return None
            running.remove(self.device)
            return 1 if self.name == "clearance" else 0

    monkeypatch.setattr(subprocess, "Popen", Process)
    assert launcher.main(["--gpus", indices, "--out", str(tmp_path)]) == 1
    assert not running
    assert [method for method, _ in started] == list(launcher.METHODS)
    assert [gpu for _, gpu in started] == (["6"] * 4 if indices == "0" else ["6", "2", "2", "2"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "6,2"
    for method in launcher.METHODS:
        assert (tmp_path / method / "train.log").read_text() == method


def test_real_subprocess_subset_and_log(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    code = "import os, sys; print(os.environ['CUDA_VISIBLE_DEVICES']); print('err', file=sys.stderr)"
    monkeypatch.setattr(launcher, "_command", lambda *_: [sys.executable, "-u", "-c", code])
    args = ["--methods", "swing,direct", "--out", str(tmp_path), "--gpus", "3,7"]
    assert launcher.main(args) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["direct", "swing"]
    assert (tmp_path / "swing" / "train.log").read_text() == "3\nerr\n"
    assert (tmp_path / "direct" / "train.log").read_text() == "7\nerr\n"


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_cancel_active_sessions_and_skip_queue(monkeypatch, tmp_path, sig):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    previous = signal.getsignal(sig)
    stopped, waited = [], []
    pids = iter([111, 222])

    class Process:
        def __init__(self, *a, **kw):
            self.pid = next(pids)

        def wait(self, timeout):
            waited.append(self.pid)

    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(launcher.time, "sleep", lambda _: signal.getsignal(sig)(sig, None))
    monkeypatch.setattr(os, "killpg", lambda pid, signum: stopped.append((pid, signum)))
    assert launcher.main(["--gpus", "0,1", "--out", str(tmp_path)]) == 128 + sig
    assert stopped == [(111, signal.SIGTERM), (222, signal.SIGTERM)]
    assert waited == [111, 222]
    assert signal.getsignal(sig) == previous
    assert not (tmp_path / "swing").exists()


def test_pff_is_opt_in_with_shorter_sequence(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    args = ["--methods", "probability,pff15", "--gpus", "1,6", "--out", str(tmp_path), "--dry-run"]
    assert launcher.main(args) == 0
    _, p, f = capsys.readouterr().out.splitlines()
    assert "--foothold-method probability" in p and "--steps 64" in p
    assert "--foothold-method pff15" in f and "--num-envs 128 --steps 32" in f
    assert f.startswith("CUDA_VISIBLE_DEVICES=6 ")
    assert launcher.main([*args, "--steps", "48"]) == 0
    assert capsys.readouterr().out.count("--steps 48") == 2


def test_six_lock_jobs_are_independent(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,1,7,5,6,0")
    out = tmp_path / "lock"
    assert launcher.main(["--lock-matrix", "--gpus", "0,1,2,3,4,5", "--out", str(out), "--dry-run"]) == 0
    _, *lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and not out.exists()
    for i, line in enumerate(lines):
        method = ("probability", "clearance")[i % 2]
        mode = ("free", "locked", "spatial")[i // 2]
        assert line.startswith("CUDA_VISIBLE_DEVICES=" + "417560"[i])
        assert f"--out {out / (method + '-' + mode)}" in line
        assert f"--foothold-method {method}" in line
        assert f"--foothold-control {mode} --epochs 3 --lr 2e-5" in line
    with pytest.raises(SystemExit):
        launcher.main(["--lock-matrix", "--methods", "direct", "--dry-run"])
