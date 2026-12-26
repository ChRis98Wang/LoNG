"""End-to-end CPU check of the PFF manager contract, collection and PPO replay."""

from pathlib import Path

import pytest
import torch

from long_t1 import train
from long_t1.isaac import toy_train
from long_t1.isaac.pff_labels import PFFLabels, field_loss
from long_t1.pff import PFF
from long_t1.phase import PhaseConfig
from long_t1.placement import Lattice
from long_t1.ppo import update
from long_t1.run import make_model

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"


class Sim:
    """One toy, one flat lane, three asynchronous rows. Failures and timeouts reset in-step."""

    autoreset = True
    n = 3

    def __init__(self, cfg):
        boxes = torch.zeros(2, 96, 5)
        boxes[0, 0] = torch.tensor([0.22, 0.15, 0.04, 0.04, 0.05])
        self.levels = torch.tensor([0, 1, 0])
        self.lattice = Lattice()
        self.provider = PFFLabels(boxes, "cpu", PhaseConfig(**cfg["phase"]))
        self.tick = 0

    def obs(self):
        shapes = {
            "proprio": (47,),
            "goal": (5,),
            "phase": (8,),
            "grid": (2, 40, 30),
            "timing": (2,),
            "terrain": (1, 40, 30),
            "wide": (1, 32, 32),
            "remaining": (1,),
            "contact": (4,),
            "feet": (4, 36),
        }
        obs = {key: torch.zeros(self.n, *shape) for key, shape in shapes.items()}
        obs["proprio"][:, 0] = 0.2
        obs["proprio"][:, 8] = -1
        obs["phase"][:, 1::2] = 1
        obs["goal"][:, [0, 3]] = 1
        obs["timing"][:, 1] = float(self.tick in (0, 5))
        obs["grid"][:, 0] = 0.01 * torch.randn(self.n, 40, 30)
        obs["grid"][:, 1] = 1
        candidates = self.lattice(obs["proprio"], obs["goal"])
        centres = torch.zeros(self.n, 4, 3)
        centres[:, :, :2] = self.lattice.neutral
        centres[:, :, 2] = torch.tensor([0.022, 0.022, 0.070, 0.070])
        obs["pff_labels"] = self.provider(
            self.levels,
            torch.zeros(self.n, 3),
            torch.zeros(self.n),
            centres,
            candidates,
            obs["proprio"][:, :2],
        )
        obs["pff_valid"] = (self.levels == 0).float()[:, None]
        return obs

    def step(self, action):
        assert action.shape == (self.n, 12)
        self.tick += 1
        term = torch.tensor([self.tick == 2, False, self.tick == 6])
        trunc = torch.tensor([False, self.tick == 4, False])
        rows = [
            {"reason": "timeout" if trunc[i] else "failure"}
            for i in range(self.n)
            if term[i] or trunc[i]
        ]
        self.final_obs = self.obs() if trunc.any() else None
        obs = self.obs()
        return obs, torch.randn(self.n, 2), term, trunc, rows


@pytest.mark.parametrize("flat_only", [False, True])
def test_manager_pff_collect_reset_replay_and_joint_update(flat_only):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(230)
            _rollout_and_update(flat_only)
    finally:
        torch.set_num_threads(threads)


def _rollout_and_update(flat_only):
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(CONFIG))
    toy_train.configure_placement(cfg, "pff-lite")
    assert "pff" in cfg and cfg["train"]["hidden"] == 448
    cfg["train"].update(device="cpu", num_envs=Sim.n, epochs=1, minibatches=1)
    cfg["actor_schema"] = "t1-odo-z-v1"
    model = make_model(cfg, "cpu")
    assert isinstance(model, PFF)
    sim = Sim(cfg)
    if flat_only:
        sim.levels.fill_(1)
    snapshot = {}
    args, state, _, rows = train.collect(
        sim,
        model,
        model.initial_state(sim.n),
        sim.obs(),
        6,
        "cpu",
        policy_snapshot=snapshot,
    )
    batch, initial, _, _, values, _, _, term, trunc = args
    assert "pff_routes" not in batch and "estimated_step" not in batch
    assert batch["pff_labels"].shape == (6, sim.n, 150)
    assert state.shape == (8, sim.n, 448)
    assert len(rows) == 3 and term.sum() == 2 and trunc.sum() == 1
    assert not state[:, 2].any() and state[:, :2].abs().sum() > 0
    with torch.no_grad():
        out, _, _ = model.sequence(batch, initial, term | trunc)
        torch.testing.assert_close(out.mean, snapshot["old_mean"], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(out.value, values, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(out.state, state, atol=2e-5, rtol=1e-5)
        expected, _ = field_loss(
            model._seq_placement, batch["pff_labels"], batch["pff_valid"].squeeze(-1)
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    before = model.field.weight.detach().clone()
    metrics = update(
        model, optimizer, *args, cfg=toy_train.build_ppo_config(cfg), **snapshot
    )
    assert metrics["optimizer_steps"] == 1 and metrics["first_exact_kl"] < 1e-8
    assert metrics["pff_loss"] == pytest.approx(expected.item(), abs=1e-6)
    assert model.encoder.skip.weight.grad.abs().sum() > 0
    if flat_only:
        assert (
            metrics["pff_valid_fraction"]
            == metrics["pff_loss"]
            == metrics["pff_grad"]
            == 0
        )
        assert not any(k.startswith("pff_") and k.endswith("_brier") for k in metrics)
        assert torch.equal(before, model.field.weight)
        return
    assert metrics["pff_valid_fraction"] == pytest.approx(2 / 3)
    assert "pff_land_brier" not in metrics
    assert all(metrics["pff_" + k + "_brier"] >= 0 for k in ("swing", "roll"))
    assert all(
        torch.isfinite(g).all() and g.abs().sum() > 0
        for g in model.field.weight.grad.split((100, 50))
    )
    assert not torch.equal(before, model.field.weight)


def test_pff_manager_transition_to_toys():
    pytest.importorskip("isaaclab")
    from long_t1.isaac.toy_register import launch_toy

    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(CONFIG))
    toy_train.configure_placement(cfg, "pff-lite")
    cfg["train"].update(device="cpu", num_envs=2)
    train.setup("cpu", 1, 19)
    with launch_toy(cfg, 19) as env:
        obs, _ = env.reset()
        s = env.command_manager.get_term("goal").state
        assert set(obs["policy"]) == {"proprio", "phase", "goal", "timing", "grid"}
        assert s.curriculum.stage_name == "walk" and not s.boxes[..., 4].any()
        assert not obs["critic"]["pff_valid"].any()
        assert obs["critic"]["pff_labels"].shape == (2, 150)
        model = make_model(cfg, "cpu").eval()
        with torch.no_grad():
            mu, _ = model.act(
                obs["policy"], model.initial_state(2), placement_trace=s.placement_trace
            )
        s.curriculum.level = 0
        s.limit[:] = 1
        new_obs, _, _, _, info = env.step(mu)
        assert all(row["stage"] == "walk" for row in info["episodes"])
        assert new_obs["critic"]["pff_valid"].all()
        assert (s.boxes[:, :, 4] > 0).sum().item() == 8
