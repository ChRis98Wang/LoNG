"""Field PPO must keep Adam state and clipping local to each supervised task."""

from copy import deepcopy

import pytest
import torch
from test_actor_head import Impacts, build

from long_t1.isaac.mixed import WALK
from long_t1.isaac.toy_train import build_ppo_config
from long_t1.k_lead import lead_loss
from long_t1.model import mirror_action
from long_t1.ppo import clipped_policy, gae, terrain_loss, update
from long_t1.train import collect


def field_step(model, optimizer, cfg, skip=()):
    env = Impacts()
    args, *_ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        scene_levels=torch.tensor([0, WALK]),
    )
    batch = args[0]
    if "geometry" in skip:
        batch["_toy_mask"].zero_()
    if "event" in skip:
        batch["_leg_targets"].fill_(-1)
    if "lead" in skip:
        batch["_k_targets"].fill_(-1)
    result = update(model, optimizer, *args, cfg=build_ppo_config(cfg))
    assert result["optimizer_steps"] == 1
    for key in ("geometry", "event", "lead"):
        assert result[f"{key}_optimizer_steps"] == int(key not in skip)


@pytest.mark.parametrize(
    "skip", [("event",), ("lead",), ("geometry",), ("geometry", "event", "lead")]
)
def test_missing_supervision_preserves_weights_and_adam_moments(skip):
    model, cfg = build("full")
    opt = torch.optim.Adam(model.parameters(), lr=2e-5)
    field_step(model, opt, cfg)  # Populate the first and second moments.
    head = model.placement
    groups = {
        "geometry": (head.predict, head.local, head.path),
        "event": (head.event, head.context),
        "lead": (head.lead,),
    }
    before = {
        p: (p.detach().clone(), deepcopy(opt.state[p])) for p in head.parameters()
    }
    field_step(model, opt, cfg, skip)
    for key, layers in groups.items():
        params = [p for layer in layers for p in layer.parameters()]
        if key in skip:
            for p in params:
                weight, state = before[p]
                assert state["step"] == 1
                assert torch.equal(p, weight)
                torch.testing.assert_close(opt.state[p], state, rtol=0, atol=0)
        else:
            assert any(not torch.equal(p, before[p][0]) for p in params)
            assert all(opt.state[p]["step"] == 2 for p in params)


def test_geometry_spike_does_not_clip_event_or_lead():
    def gradients(spike):
        model, cfg = build("full")  # Resets the seed for identical rollouts.
        head = model.placement
        if spike:
            head.path.bias.register_hook(lambda grad: torch.full_like(grad, 1e5))
        field_step(model, torch.optim.Adam(model.parameters(), lr=2e-5), cfg)
        return head.path.bias.grad, head.event.bias.grad, head.lead.bias.grad

    baseline, event, lead = gradients(False)
    spiked, other_event, other_lead = gradients(True)
    assert baseline.norm() < 0.1 < spiked.norm() <= 1.001
    assert event.norm() > 0 and lead.norm() > 0
    torch.testing.assert_close(other_event, event, rtol=0, atol=0)
    torch.testing.assert_close(other_lead, lead, rtol=0, atol=0)


def test_full_each_loss_only_reaches_its_intended_parameters():
    model, _ = build("full")
    env = Impacts()
    args, *_ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        scene_levels=torch.tensor([0, WALK]),
    )
    obs, state, actions, old_logp, values, rewards, future, failed, timeout = args
    replay = {k: v for k, v in obs.items() if not k.startswith("_")}
    out, pred, reflected = model.sequence(replay, state, failed | timeout)
    advantage, returns = gae(rewards, values, future, failed, timeout)
    ratio = (out.dist.log_prob(actions) - old_logp).exp()
    head, raw = model.placement, model._seq_placement
    geometric, _ = head.auxiliary_loss(
        raw, obs["placement_labels"], mask=obs["_toy_mask"]
    )
    event = head.event_loss(raw, obs["lock_route"], obs["_leg_targets"])
    lead = lead_loss(model._lead_logits, obs["_k_targets"])
    losses = {
        "ppo": (
            clipped_policy(ratio, advantage, 0.2).sum(),
            {"encoder", "cell", "policy_head", "log_std"},
        ),
        "symmetry": (
            (reflected - mirror_action(out.mean.detach())).square().mean(),
            {"encoder", "cell", "policy_head"},
        ),
        "terrain": (terrain_loss(pred, obs["terrain"]), {"decoder", "cell", "encoder"}),
        "value": ((out.value - returns).square().mean(), {"stability", "navigation"}),
        "geometry": (geometric, {"predict", "local", "path"}),
        "event": (event, {"event", "context"}),
        "lead": (lead, {"lead"}),
    }
    for name, (loss, expected) in losses.items():
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        reached = {
            key.removeprefix("placement.").split(".")[0]
            for key, p in model.named_parameters()
            if p.grad is not None and p.grad.any()
        }
        assert reached == expected, name
        if name == "ppo":
            extra = model.policy_head[0].weight.grad[:, model.hidden + 20 :]
            assert all(x.any() for x in extra.split((8, 40, 4), dim=1))


def test_empty_lane_neither_dilutes_k_lead_loss_nor_steps_its_optimizer():
    def run(minibatches):
        model, cfg = build("full")
        cfg["train"]["minibatches"] = minibatches
        env = Impacts()
        args, *_ = collect(
            env,
            model,
            model.initial_state(2),
            env.observation(),
            8,
            "cpu",
            scene_levels=torch.tensor([0, WALK]),
        )
        # Constant weights isolate the effect of splitting toy and empty lanes.
        return update(
            model,
            torch.optim.Adam(model.parameters(), lr=0.0),
            *args,
            cfg=build_ppo_config(cfg),
        )

    joined, split = run(1), run(2)
    assert split["optimizer_steps"] == 2
    for head in ("geometry", "lead", "event"):
        assert (
            joined[f"{head}_optimizer_steps"] == split[f"{head}_optimizer_steps"] == 1
        )
    for key in ("k_lead_loss", "leg_event_loss"):
        assert split[key] == pytest.approx(joined[key]) and split[key] > 0
