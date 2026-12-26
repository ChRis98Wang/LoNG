import json
import shutil
import subprocess
from datetime import datetime
from types import SimpleNamespace

import pytest

from long_t1.experiment import _revision, record_run


def test_non_toy_does_not_touch_output(tmp_path):
    assert record_run(tmp_path / "ignored", {}, 0, 1) is None
    assert not (tmp_path / "ignored").exists()
    assert _revision(tmp_path) == {"commit": None, "branch": None, "dirty": None}


def test_append_resume_and_config_digest(tmp_path):
    cfg = {"toy": {"curriculum": {"staged": True}}, "camera": {"width": 288},
           "train": {"seed": 11, "num_envs": 128, "steps": 32, "private": "do-not-print"}}
    out = tmp_path / "run"
    first = record_run(out, cfg, 0, 20, baseline="task_fmn")
    state = SimpleNamespace(stage_name="brake", level=13, toy_count=0)
    second = record_run(out, dict(reversed(list(cfg.items()))), 20, 4, curriculum=state)
    lines = (out / "experiment.jsonl").read_text(encoding="utf-8")
    assert list(map(json.loads, lines.splitlines())) == [first, second]
    assert "do-not-print" not in lines
    assert first["experiment_id"] == "T1-20261226-02"
    assert datetime.fromisoformat(first["timestamp_utc"]).utcoffset().total_seconds() == 0
    assert first["method"] == "task_fmn" and not first["resume"]
    assert second["method"] == "risk" and second["resume"]
    assert (second["stage"], second["level"], second["toy_count"]) == ("brake", 13, 0)
    assert (second["start_iteration"], second["end_iteration"], second["effective_seed"]) == (21, 24, 31)
    assert second["config_sha256"] == first["config_sha256"]
    assert second["camera"]["width"] == 288 and second["train"]["steps"] == 32
    cfg["placement"] = {"method": "swing"}
    assert record_run(out, cfg, 0, 1, baseline="task_fmn")["method"] == "swing"
    cfg["pff"] = {}
    cfg["toy"] = {}
    legacy = record_run(out, cfg, 0, 1, resume=True)
    assert legacy["experiment_id"] == "legacy" and legacy["resume"]
    assert legacy["method"] == "pff15" and legacy["config_sha256"] != first["config_sha256"]


@pytest.mark.skipif(not shutil.which("git"), reason="git unavailable")
def test_revision_tracks_source_and_dirty_worktree(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q", "-b", "probe")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "initial", "--allow-empty", "--no-gpg-sign")
    assert _revision(tmp_path) == {"commit": git("rev-parse", "HEAD"), "branch": "probe", "dirty": False}
    (tmp_path / "change").touch()
    assert _revision(tmp_path)["dirty"] is True
    git("checkout", "-q", "--detach", "HEAD")
    assert _revision(tmp_path)["branch"] is None


def test_pff_lite_method_and_resume(tmp_path):
    from long_t1.isaac.toy_train import configure_placement
    from long_t1.run import make_model

    cfg = {"toy": {"curriculum": {"staged": True}}, "train": {"seed": 23}, "ppo": {}}
    configure_placement(cfg, None)
    assert record_run(tmp_path, cfg, 0, 3)["method"] == "risk"
    with pytest.raises(ValueError, match="Unknown foothold method"):
        configure_placement(cfg, "pff15")
    configure_placement(cfg, "pff-lite")
    assert cfg["pff"] == {"schema": "t1-pff-lite-v1"}
    assert cfg["train"] == {"seed": 23, "hidden": 448, "num_envs": 128, "steps": 32}
    assert cfg["ppo"] == {"risk_field": 0.0, "placement_weight": 0.5}
    row = record_run(tmp_path, cfg, 0, 3)
    assert row["method"] == "pff-lite" and row["experiment_id"] == "T1-20261226-03"
    assert row["pff"] == cfg["pff"]
    cfg["train"]["steps"] = 16
    configure_placement(cfg, None, resuming=True)
    assert cfg["train"]["steps"] == 16
    with pytest.raises(ValueError, match="Cannot change"):
        configure_placement(cfg, "direct", resuming=True)
    cfg["pff"] = {"schema": "t1-pff-v1", "recent": 64, "long": 136}
    with pytest.raises(ValueError, match="PFF15"):
        configure_placement(cfg, None, resuming=True)
    with pytest.raises(ValueError, match="PFF15"):
        make_model(cfg, "cpu")
