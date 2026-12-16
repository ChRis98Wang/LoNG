"""Short CPU rollout with real physics, truncation bootstrap, resume and evaluation."""
import json
from pathlib import Path

import pytest
import torch

from long_t1.env import T1Env
from long_t1.evaluate import evaluate
from long_t1.run import load_config, make_model, setup, upgrade_tof
from long_t1.train import collect, main

CONFIG = Path(__file__).resolve().parents[1] / 'configs/t1.toml'


def test_bootstrap_before_partial_reset():
    cfg = load_config(CONFIG)
    cfg['train']['hidden'] = 32
    cfg['camera'].update(width=16, height=12, delay_steps=0, drop_prob=0)
    setup("cpu", 1, 42)
    env = T1Env(cfg, 2, seed=4)
    obs = env.reset()
    env.limit[1] = 1
    m = make_model(cfg, 'cpu')
    state = m.initial_state(2)
    values = []
    original = m.values

    def spy(inputs, memory):
        values.append((inputs['remaining'].clone(), memory.clone(), original(inputs, memory)))
        return values[-1][-1]

    m.values = spy
    batch, state, obs, rows = collect(env, m, state, obs, 2, 'cpu')
    assert rows[0]['reason'] == 'timeout'
    assert values[0][0].item() == 0
    assert values[0][1].abs().sum() > 0
    torch.testing.assert_close(batch[6][0, 1], values[0][2][0])
    torch.testing.assert_close(batch[6][0, 0], batch[4][1, 0])
    assert batch[0]['remaining'][1, 1] == 1
    replay = m.sequence(batch[0], batch[1], batch[7] | batch[8])[0]
    torch.testing.assert_close(replay.value, batch[4])
    torch.testing.assert_close(replay.dist.log_prob(batch[2]), batch[3], atol=1e-5, rtol=1e-4)
    env.close()


def test_train_resume_evaluate(tmp_path, monkeypatch):
    out = tmp_path / "run"
    main(["--config", str(CONFIG), "--hidden", "32", "--num-envs", "2",
          "--iterations", "1", "--epochs", "1", "--minibatches", "1",
          "--steps", "5", "--out", str(out), "--hind-shift", "0.025"])
    checkpoint = out / "latest.pt"
    main(["--resume", str(checkpoint), "--iterations", "1", "--out", str(out)])
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["iteration"] == 2
    assert saved["config"]["phase"]["hind_shift"] == .025
    assert saved["config"]["explicit_tof_resolution"]
    from long_t1.env import BUDGET_S
    monkeypatch.setitem(BUDGET_S, "flat", .12)
    metrics = evaluate(checkpoint, episodes=2, seed=60, output=out / "eval.json")
    assert metrics == evaluate(checkpoint, episodes=2, seed=60)
    assert metrics["timeout_rate"] == 1
    assert json.loads((out / "eval.json").read_text())["camera"] == saved["config"]["camera"]


@pytest.mark.parametrize("width,height,explicit", [(72, 42, True), (72, 48, False), (288, 190, False)])
def test_preserve_selected_tof_resolution(width, height, explicit):
    cfg = {"camera": {"width": width, "height": height}, "explicit_tof_resolution": explicit}
    upgrade_tof(cfg)
    assert cfg["camera"] == {"width": width, "height": height}


def test_legacy_tof_resume_and_evaluate(tmp_path, monkeypatch, capsys):
    from long_t1.env import BUDGET_S

    main(["--hidden", "32", "--num-envs", "2", "--iterations", "1", "--epochs", "1",
          "--minibatches", "1", "--steps", "2", "--out", str(tmp_path)])
    saved = torch.load(tmp_path / "latest.pt", weights_only=True)
    legacy = tmp_path / "legacy.pt"
    saved["config"]["camera"].update(width=72, height=42)
    torch.save(saved, legacy)
    capsys.readouterr()

    monkeypatch.setitem(BUDGET_S, "flat", .12)
    result = tmp_path / "legacy_eval.json"
    with pytest.warns(UserWarning, match="288x190.*72x42"):
        evaluate(legacy, episodes=1, output=result)
    expected = dict(saved["config"]["camera"], width=288, height=190)
    assert json.loads(result.read_text())["camera"] == expected

    out = tmp_path / "resume"
    with pytest.warns(UserWarning, match="288x190.*72x42"):
        main(["--resume", str(legacy), "--iterations", "1", "--out", str(out)])
    assert "resolution=288x190" in capsys.readouterr().out
    assert torch.load(out / "latest.pt", weights_only=True)["config"]["camera"] == expected
    assert torch.load(legacy, weights_only=True)["config"]["camera"]["width"] == 72
