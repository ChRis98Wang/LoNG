"""From repository root: python -m scripts.verify_precision_gradients
Synthetic structural diagnostic, no training checkpoint and no physical simulation.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from long_t1 import ppo
from long_t1.fmn_odom import FmnOdomGRU, fmn_loss
from long_t1.isaac import precision_train, toy_train
from long_t1.isaac.mixed import WALK
from long_t1.k_lead import lead_loss
from long_t1.model import mirror_action
from long_t1.run import make_model
from long_t1.train import collect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_actor_head import Impacts


def main():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    args = precision_train.parse(
        ["--root", "unused", "--stage", "field", "--variant", "full", "--num-envs", "2", "--device", "cpu", "--epochs", "1", "--minibatches", "1"]
    )
    cfg = precision_train.settings(args)
    cfg["field_gain"] = 1.0
    model = make_model(cfg, "cpu")
    assert model.hidden == 512 and model.policy_head[0].in_features == 584
    pp = toy_train.build_ppo_config(cfg)
    h = model.placement
    with torch.no_grad():
        # Activate risk pathways, safe geometry and saturation penalty on an untrained model.
        model.policy_head[0].weight[:, 512:].normal_(std=0.1)
        model.policy_head[-1].bias[0] = 0.92
        h.predict.bias.fill_(3)
        h.path.weight.zero_()
        h.path.bias.fill_(-3)
        h.event.weight.zero_()
        h.event.bias.fill_(1)
        h.support.fill_(64)

    env = Impacts()
    batch, *_ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        scene_levels=torch.tensor([0, WALK]),
    )
    obs, state, actions, old_logp, values, rewards, future, failed, timeout = batch
    replay = {k: v for k, v in obs.items() if not k.startswith("_")}
    out, pred, mirrored = model.sequence(replay, state.detach(), failed | timeout)
    adv, returns = ppo.gae(rewards, values, future, failed, timeout, pp)
    adv = (adv - adv.mean((0, 1))) / (adv.std((0, 1), unbiased=False) + 1.0e-8)
    ratio = (out.dist.log_prob(actions) - old_logp).exp()
    pol = ppo.clipped_policy(ratio, adv, pp.clip)
    limited = values + (out.value - values).clamp(-pp.value_clip, pp.value_clip)
    val = 0.5 * torch.maximum(
        (out.value - returns).square(), (limited - returns).square()
    ).mean((0, 1))
    raw = model._seq_placement
    geom, _ = h.auxiliary_loss(raw, obs["placement_labels"], mask=obs["_toy_mask"])
    terms = {
        "policy_stab": pol[0],
        "policy_nav": pol[1],
        "value_stab": val[0],
        "value_nav": val[1],
        "entropy": -pp.entropy * out.dist.entropy().mean(),
        "recon": pp.reconstruction * ppo.terrain_loss(pred, obs["terrain"]),
        "symmetry": pp.symmetry
        * F.mse_loss(mirrored, mirror_action(out.mean.detach())),
        "saturation": 0.02 * (out.mean.abs() - 0.85).relu().square().mean(),
        "geometry": pp.placement_weight * geom,
        "event": 0.5
        * pp.placement_weight
        * h.event_loss(raw, obs["lock_route"], obs["_leg_targets"]),
        "lead": 0.01 * lead_loss(model._lead_logits, obs["_k_targets"]),
    }

    def group(name):
        if name.startswith("placement."):
            return {
                "predict": "geometry",
                "local": "geometry",
                "path": "geometry",
                "context": "event",
                "event": "event",
                "lead": "lead",
            }[name.split(".")[1]]
        return name.split(".")[0]

    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.setdefault(group(name), []).append(p)

    def count(params):
        return sum(p.numel() for p in params if p.requires_grad)

    counts = {g: count(params) for g, params in groups.items()}
    gru = FmnOdomGRU()
    report = {
        "source": "ChRis98Wang/LoNG FMN",
        "data": "Synthetic test_actor_head.Impacts, 8 steps x 2 envs (one toy lane, one walk lane). No simulation or trained weights.",
        "settings": "torch CPU FP32, 1 thread, seed 23, hidden 512, field_gain=1. Synthetic nonzero first-layer condition columns, forced geometry and event biases, support=64, final bias[0]=0.92 to exercise saturation.",
        "torch": str(torch.__version__),
        "trainable_scalars": counts,
        "LoNG_total_excluding_separate_GRU": sum(counts.values()),
        "inference_actor_excluding_GRU_log_std_critics_decoder": sum(
            counts[g]
            for g in ("encoder", "cell", "policy_head", "geometry", "event", "lead")
        ),
        "odometry_GRU": count(gru.parameters()),
        "total_including_GRU": sum(counts.values()) + count(gru.parameters()),
        "event_valid_positive": [
            int((obs["_leg_targets"] >= 0).sum()),
            int((obs["_leg_targets"] == 1).sum()),
        ],
        "lead_valid_positive": [
            int((obs["_k_targets"] >= 0).sum()),
            int((obs["_k_targets"] == 1).sum()),
        ],
        "gradient_convention": "Weighted per-loss parameter group L2 before clipping. Absent keys have no or zero derivative. Synthetic magnitudes do not compare training effectiveness.",
        "gradient_l2": {},
    }

    def norm(params):
        return (
            sum(
                float(p.grad.detach().double().square().sum())
                for p in params
                if p.grad is not None
            )
            ** 0.5
        )

    for key, loss in terms.items():
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        norms = {g: norm(ps) for g, ps in groups.items()}
        report["gradient_l2"][key] = {g: val for g, val in norms.items() if val > 0}
        if key in ["geometry", "event", "lead"]:
            assert list(report["gradient_l2"][key]) == [key], report["gradient_l2"][key]
        elif key.startswith("value"):
            assert list(report["gradient_l2"][key]) == [
                {"value_stab": "stability", "value_nav": "navigation"}[key]
            ]
        else:
            assert not {
                "event",
                "geometry",
                "lead",
                "stability",
                "navigation",
            }.intersection(report["gradient_l2"][key])
    model.zero_grad(set_to_none=True)
    pol.sum().backward(retain_graph=True)
    w = model.policy_head[0].weight.grad
    report["ppo_actor_first_layer_l2_by_columns"] = {
        key: float(x.double().norm())
        for key, x in zip(
            ["SRU", "error_valid", "phase", "risk", "map", "lead"],
            w.split((512, 12, 8, 8, 40, 4), dim=1),
        )
    }
    assert min(report["ppo_actor_first_layer_l2_by_columns"].values()) > 0
    model.zero_grad(set_to_none=True)
    combined = sum(terms.values())
    combined.backward()
    independent = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    err = {}
    orig_clip = ppo._clip_groups

    def probe_clip(sets, max_norm, *, supervised=None):
        for name, p in model.named_parameters():
            if p.grad is None:
                assert name not in independent
            else:
                err[name] = float((independent[name] - p.grad).abs().max())
                torch.testing.assert_close(
                    independent[name], p.grad, atol=1e-5, rtol=1e-4
                )
        return orig_clip(sets, max_norm, supervised=supervised)

    with patch.object(ppo, "_clip_groups", probe_clip):
        stats = ppo.update(
            model, torch.optim.SGD(model.parameters(), lr=0), *batch, cfg=pp
        )
    assert err and stats["optimizer_steps"] == 1
    report["match_against_production_PPO_before_clipping"] = {
        "max_abs_diff": max(err.values()),
        "loss": stats["loss"],
        "loss_from_terms": float(combined.detach()),
        "parameter_tensors": len(err),
    }
    features = torch.randn(512, 2, 47) * 0.1
    reset = torch.zeros(512, 2, dtype=torch.bool)
    reset[0, :] = True
    reset[68, 0] = True
    pred, _ = gru(features, gru.initial_state(2), reset)
    model.zero_grad(set_to_none=True)
    fmn_loss(pred, torch.zeros_like(pred[..., :3]), reset)[0].backward()
    assert norm(model.parameters()) == 0 and norm(gru.parameters()) > 0
    report["standalone_GRU_probe_512_ticks"] = {
        "GRU_l2": norm(gru.parameters()),
        "LoNG_l2": norm(model.parameters()),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
