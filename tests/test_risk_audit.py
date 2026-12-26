"""CPU regressions for risk labels, actor features and checkpoint compatibility."""

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from long_t1.isaac import toy_train
from long_t1.isaac.task import terrain_targets
from long_t1.isaac.toy_world import toy_courses
from long_t1.ppo import PPOConfig, risk_field_loss, update
from long_t1.run import make_model


@pytest.fixture
def cfg():
    settings = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(settings))
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["train"].update(hidden=32, device="cpu", threads=1, epochs=1, minibatches=1)
    return cfg


def test_point_labels_and_single_footprint(cfg):
    head = make_model(cfg, "cpu").risk_field
    hazard = torch.zeros(1, 1, 1, 40, 30)
    hazard[0, 0, 0, 10, 15] = 0.025
    occupied = (hazard[:, :, 0, :27, 5:25] > 0.015).float()
    logits = (2 * occupied - 1) * 20
    loss, brier = risk_field_loss(logits, hazard)
    assert loss < 1e-6 and brier < 1e-6
    front, rear = head.footprint_fields(occupied)
    torch.testing.assert_close(front, occupied)
    expected = torch.zeros_like(occupied)
    expected[0, 0, 9:12, 10] = torch.tensor([45, 50, 45]) / 140
    torch.testing.assert_close(rear, expected)


def test_dense_course_retains_gaps(cfg):
    # Feed perfect occupancy to the head to isolate geometry from learning.
    n = 21
    boxes = torch.from_numpy(toy_courses("toy_l11_96", 2026)[1]).expand(n, -1, -1)
    pos = torch.zeros(n, 3)
    pos[:, 0] = torch.linspace(1, 2, n)
    pos[:, 2] = 0.4
    terrain = terrain_targets(boxes, pos, torch.zeros(n), torch.zeros(n, 4, 3))["terrain"]
    occupied = (terrain[..., :27, 5:25] > 0.015).float()
    assert 0.2 < occupied.mean() < 0.5
    head = make_model(cfg, "cpu").risk_field
    for field in head.footprint_fields(occupied):
        assert 0.2 < (field >= 0.55).float().mean() < 0.6
        torch.testing.assert_close(field.mean(), occupied.mean())


def test_unversioned_checkpoints_preserve_pooling_and_targets(cfg):
    del cfg["risk_schema"]
    head = make_model(cfg, "cpu").risk_field
    height = torch.zeros(1, 1, 1, 40, 30)
    height[..., 10, 15] = 0.05
    core = (height[:, :, 0, :27, 5:25] > 0.015).float()
    front, rear = head.footprint_fields(core)
    assert front.sum() == 9 and rear.sum() == 15
    target = core + 0.55 * (front - core) + 0.20 * (F.max_pool2d(front, 3, 1, 1) - front)
    _, brier = risk_field_loss(torch.logit(target, eps=1e-6), height, legacy_pooling=head.legacy_pooling)
    assert brier < 1e-9


def test_cli_resume_disables_trained_residual_and_supports_reenable(cfg, tmp_path, monkeypatch):
    model = make_model(cfg, "cpu")
    adam = torch.optim.Adam(model.parameters())
    # Include nonzero Adam moments so a zero gradient would still move the head.
    model.risk_field.residual.bias.sum().backward()
    adam.step()
    with torch.no_grad():
        model.risk_field.residual.bias.fill_(1)
    checkpoint = tmp_path / "resume.pt"
    torch.save({"config": cfg, "model": model.state_dict(), "optimizer": adam.state_dict(),
                "iteration": 1}, checkpoint)
    resumed = []
    monkeypatch.setattr(toy_train.toy_register, "launch_toy", lambda *_: nullcontext(object()))
    monkeypatch.setattr(toy_train.long_train, "run",
                        lambda env, cfg, model, adam, ppo, *_: resumed.append((cfg, model, adam, ppo)))
    toy_train.main(["--resume", str(checkpoint), "--risk-weight", "0", "--out", str(tmp_path)])
    saved_cfg, off, optimizer, ppo = resumed[0]
    assert saved_cfg["ppo"]["risk_field"] == ppo.risk_field == 0
    shapes = {"proprio": (47,), "goal": (5,), "grid": (2, 40, 30), "phase": (8,), "timing": (2,)}
    public = {key: torch.zeros(2, *shape) for key, shape in shapes.items()}
    public["proprio"][:, 8] = -1
    extra = {"contact": (4,), "terrain": (1, 40, 30), "wide": (1, 32, 32), "feet": (4, 36),
             "remaining": (1,)}
    frame = {**public, **{key: torch.zeros(2, *shape) for key, shape in extra.items()}}
    batch = {key: value.unsqueeze(0) for key, value in frame.items()}
    initial = off.initial_state(2)
    done = torch.zeros(1, 2, dtype=torch.bool)
    with torch.no_grad():
        mean, _ = off.act(public, initial)
        enabled, _ = model.act(public, initial)
        torch.testing.assert_close(enabled - mean, 0.15 * torch.ones_like(mean).tanh())
        torch.testing.assert_close(off(frame, initial).mean, mean)
        out, _, _ = off.sequence(batch, initial, done)
        torch.testing.assert_close(out.mean[0], mean)
        assert off._seq_risk_logits is None
        actions = out.dist.sample()
    stats = update(off, optimizer, batch, initial, actions, out.dist.log_prob(actions), out.value,
                   torch.ones_like(out.value), torch.zeros_like(out.value), done, done, cfg=ppo)
    assert stats["risk_field_loss"] == stats["risk_head_grad_norm"] == 0
    for old, new in zip(model.risk_field.parameters(), off.risk_field.parameters()):
        assert new.grad is None and torch.equal(old, new)
    on = make_model(cfg, "cpu")
    on.load_state_dict(off.state_dict(), strict=True)
    optimizer_on = torch.optim.Adam(on.parameters())
    optimizer_on.load_state_dict(optimizer.state_dict())
    batch["hazard"] = batch["terrain"]
    with torch.no_grad():
        out, _, _ = on.sequence(batch, initial, done)
        actions = out.dist.sample()
        torch.testing.assert_close(out.mean[0], on.act(public, initial)[0])
    stats = update(on, optimizer_on, batch, initial, actions, out.dist.log_prob(actions), out.value,
                   torch.ones_like(out.value), torch.zeros_like(out.value), done, done,
                   cfg=toy_train.build_ppo_config(cfg))
    assert stats["risk_field_loss"] > 0 and stats["risk_head_grad_norm"] > 0


@pytest.mark.parametrize("weight", [-0.1, float("inf"), float("nan")])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError, match="risk weight"):
        PPOConfig(risk_field=weight)
