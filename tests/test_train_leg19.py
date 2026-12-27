"""GPU-free checks of the physical-card V19 sizing launcher."""

import json
import subprocess

import pytest

from scripts import train_leg19 as fit


def rows(trial, n):
    return [
        {
            "iteration": i,
            "leg_trial": trial,
            "num_envs": n,
            "steps": 64,
            "samples": n * 64,
            "active_toy": 0.1,
            "accepted_samples": n * 64 * 3,
            "optimizer_steps": 12,
            "optimizer_steps_planned": 12,
            "odo_updates": i // 2,
            "previous_iter_wall_s": 3 if i == 11 else 2,
        }
        for i in range(1, 13)
    ]


def card(trial, index, *args):
    return fit.Card(trial, index, f"GPU-id{index}", 24576)


def measured(c, n, mib):
    return fit.Measurement(c.trial, n, mib, mib + 128, 5600, 16800, 12)


def test_preview_never_touches_gpu_or_run_dirs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fit, "idle", lambda *_: pytest.fail("GPU query"))
    for host in ("4004", "2101"):
        fit.main([host, "--root", str(tmp_path)])
    text = capsys.readouterr().out
    assert "4004/2 precision  first probe=608" in text
    assert "2101/1 field  first probe=576" in text
    assert "2101/3 geometry  first probe=576" in text
    assert not list(tmp_path.iterdir())


def test_wall_is_aligned_and_includes_save():
    stats = fit.summarize(
        "field", 576, rows("field", 576), [20000, 20500, 21000], 21100
    )
    assert stats.steady_mib == 20500 and stats.max_mib == 21100
    assert stats.accepted_per_s == 9 * 3 * 576 * 64 / 19


@pytest.mark.parametrize(
    "key,value",
    [("odo_updates", 0), ("optimizer_steps", 1), ("steps", 16), ("active_toy", 0)],
)
def test_incomplete_workload_does_not_qualify(key, value):
    batch = rows("geometry", 576)
    for row in batch:
        row[key] = value
    with pytest.raises(RuntimeError):
        fit.summarize("geometry", 576, batch, [20000] * 3, 20100)


def test_paired_launch_uses_one_common_verified_size(monkeypatch, tmp_path):
    monkeypatch.setattr(fit, "idle", card)
    calls = []

    def run(c, folder, envs):
        calls.append((c.index, envs))
        assert folder.is_dir()
        return measured(c, envs, (18500 if envs == 576 else 20100) + 100 * c.index)

    launches = []
    monkeypatch.setattr(fit, "probe", run)
    monkeypatch.setattr(fit, "launch", launches.extend)
    fit.main(["2101", "--launch", "--root", str(tmp_path)])
    assert set(calls) == {(1, 576), (3, 576), (1, 640), (3, 640)}
    assert [j.gpu for j in launches] == ["GPU-id3", "GPU-id1"]
    for j in launches:

        def arg(name, cmd=j.command):
            return cmd[cmd.index(name) + 1]

        assert arg("--num-envs") == "640" and arg("--iterations") == "50000"
        assert arg("--device") == "cuda:0" and arg("--steps") == "64"
        assert arg("--epochs") == "3" and arg("--minibatches") == "4"
        assert "--resume" not in j.command and "--smoke" not in j.command
        assert j.output == tmp_path / "2101" / arg("--leg-trial")


@pytest.mark.parametrize("oom", [True, False])
def test_reduces_after_oom_or_peak_and_never_uses_unmeasured_value(
    monkeypatch, tmp_path, oom
):
    monkeypatch.setattr(fit, "idle", card)
    sizes = []

    def run(c, folder, envs):
        sizes.append(envs)
        if len(sizes) == 1:
            return None if oom else measured(c, envs, 22700)
        return measured(c, envs, 20200)

    monkeypatch.setattr(fit, "probe", run)
    n = fit.calibrate([card("precision", 2)], 20480, 608, tmp_path)
    assert n == sizes[1] < sizes[0] and n % 32 == 0


def test_busy_gpu_small_card_and_prior_run_never_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(
        fit, "smi", lambda gpu, q: "GPU-abc, 24576" if "uuid" in q else "312"
    )
    with pytest.raises(RuntimeError, match="already has compute"):
        fit.main(["4004", "--launch", "--root", str(tmp_path)])
    monkeypatch.setattr(fit, "smi", lambda gpu, q: "GPU-abc, 20500")
    with pytest.raises(RuntimeError, match="2 GiB"):
        fit.main(["4004", "--launch", "--root", str(tmp_path)])
    (tmp_path / "4004/precision").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        fit.main(["4004", "--launch", "--root", str(tmp_path)])


def test_measure_whole_gpu_during_real_iterations_only(monkeypatch, tmp_path):
    c = card("geometry", 3)

    class Fake:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == c.uuid
            assert cmd[cmd.index("--iterations") + 1] == "12"
            self.k = 0
            (tmp_path / c.trial).mkdir()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return 0 if self.k == 12 else None

        def wait(self, timeout):
            with (tmp_path / c.trial / "metrics.jsonl").open("a") as out:
                print(json.dumps(rows(c.trial, 576)[self.k]), file=out)
            self.k += 1
            raise subprocess.TimeoutExpired("simulator", 1)

    monkeypatch.setattr(fit.subprocess, "Popen", Fake)
    samples = iter([22000] + [20300] * 10 + [500])
    monkeypatch.setattr(fit, "smi", lambda gpu, q: str(next(samples)))
    result = fit.probe(c, tmp_path, 576)
    assert result.steady_mib == 20300 and result.max_mib == 22000


def test_no_common_size_means_no_production(monkeypatch, tmp_path):
    monkeypatch.setattr(fit, "idle", card)
    monkeypatch.setattr(fit, "launch", lambda *_: pytest.fail("unexpected launch"))
    monkeypatch.setattr(
        fit,
        "probe",
        lambda c, folder, envs: measured(c, envs, 17000 if c.index == 1 else 22500),
    )
    with pytest.raises(RuntimeError, match="No shared"):
        fit.main(["2101", "--launch", "--root", str(tmp_path)])


def test_fully_accepted_final_row_is_outside_throughput_window():
    batch = rows("geometry", 576)
    for r in batch[2:-1]:
        r["optimizer_steps"] = 1
    with pytest.raises(RuntimeError):
        fit.summarize("geometry", 576, batch, [20000] * 3, 20100)
