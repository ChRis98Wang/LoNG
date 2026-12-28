"""V20 direct actor inputs, sensor-only inference and exact PPO command replay."""

import pytest
import torch
from test_leg_trial19 import TwoLanes

from long_t1.foot_head import mirror_condition
from long_t1.isaac import precision_train, toy_train
from long_t1.isaac.mixed import WALK
from long_t1.k_lead import lead_loss
from long_t1.k_map import map_context
from long_t1.lock import mirror_route
from long_t1.model import mirror_obs
from long_t1.ppo import update
from long_t1.run import make_model
from long_t1.train import collect

# Keep an independent contract for the six checkpoint layouts.
WIDTH = {"target": 20, "risk": 28, "map": 60, "lead": 24, "map-lead": 64, "full": 72}
RISK = ("risk", "full")
MAP = ("map", "map-lead", "full")
LEAD = ("lead", "map-lead", "full")


class Impacts(TwoLanes):
    """Asymmetric observations and a real post-action hit in the toy lane."""

    def observation(self):
        obs = super().observation()
        obs["proprio"][:, 1] = 0.1
        obs["odom_pose"][0, 0] = self.tick * 0.01
        obs["foothold_map"][0, 1, 13, 0] = 0.03
        return obs

    def step(self, action):
        peaks = torch.zeros(2, 4)
        if self.tick == 4:
            peaks[:, 3] = 75
        self.placement_trace.leg_peak_n = peaks
        return super().step(action)


def build(variant, stage="field"):
    flags = ["--root", "unused", "--stage", stage]
    if stage == "field":
        flags.extend(["--variant", variant])
    args = precision_train.parse(flags)
    cfg = precision_train.settings(args)
    cfg["train"].update(hidden=32, num_envs=2, epochs=1, minibatches=1, device="cpu")
    if stage == "field":
        cfg["field_gain"] = 1.0  # Exercise the fully active post-ramp actor.
    torch.manual_seed(23)
    model = make_model(cfg, "cpu")
    with torch.no_grad():
        # Exercise the condition even when the new input columns start at zero.
        model.policy_head[0].weight[:, model.hidden :].normal_(std=0.1)
        if stage == "field":
            head = model.placement
            head.predict.bias.fill_(3)
            head.path.weight.zero_()
            head.path.bias.fill_(-3)
            head.event.weight.zero_()
            head.event.bias.fill_(1)
            head.support.fill_(64)
    return model, cfg


def forbidden(*args, **kwargs):
    pytest.fail("Direct actors must never invoke the legacy command correction")


@pytest.mark.parametrize("variant", WIDTH)
def test_direct_condition_and_sensor_only_action(variant, monkeypatch):
    model, cfg = build(variant)
    assert cfg["actor_control"] == "foot-head-v1"
    assert model.actor_variant == cfg["actor_variant"] == variant
    assert model.policy_head[0].in_features == model.hidden + WIDTH[variant]
    assert model.placement.adjust is None
    monkeypatch.setattr(model.placement, "feedback", forbidden)
    monkeypatch.setattr(model.placement, "execute", forbidden)

    obs = Impacts().observation()
    out = model(obs, model.initial_state(2))
    condition = model._actor_condition
    assert condition.shape == (1, 2, WIDTH[variant]) and not condition.requires_grad
    x = condition[0]
    assert x[:, 8:12].eq(1).all()
    torch.testing.assert_close(x[:, 12:20], obs["phase"])
    i = 20
    if variant in RISK:
        # Equal empirical and prior weights at 64 measured executions.
        prior, measured = torch.tensor([-3.0, 1.0]).sigmoid()
        expected = torch.stack((prior, (prior + measured) / 2)).repeat(2, 4)
        torch.testing.assert_close(x[:, i : i + 8], expected)
        i += 8
    if variant in MAP:
        torch.testing.assert_close(
            x[:, i : i + 40], map_context(obs["foothold_map"]).flatten(1)
        )
        i += 40
    if variant in LEAD:
        assert model._lead_logits.shape == (1, 2, 4)
        torch.testing.assert_close(x[:, i:], model._lead_logits[0].sigmoid())
    else:
        assert model._lead_logits is None

    # Labels, contact truth and critic-only grids are absent on deployment.
    sensors = {
        k: obs[k]
        for k in (
            "grid",
            "goal",
            "proprio",
            "phase",
            "timing",
            "odom_pose",
            "foothold_map",
        )
    }
    action, state = model.act(sensors, model.initial_actor_state(2))
    torch.testing.assert_close(out.mean, action)
    torch.testing.assert_close(out.state[[0, 1, -1]], state)
    out.mean.square().sum().backward()
    assert model.policy_head[0].weight.grad[:, model.hidden :].abs().sum() > 0
    assert all(p.grad is None for p in model.placement.parameters())


@pytest.mark.parametrize("variant", WIDTH)
def test_reflection_swaps_physical_legs_lateral_axis_and_map_sectors(variant):
    x = torch.arange(6 * WIDTH[variant]).view(3, 2, -1).float()
    legs = [1, 0, 3, 2]
    pieces = []
    for start, channels in ((0, 2), (8, 1), (12, 2)):
        rows = x[..., start : start + 4 * channels].unflatten(-1, (4, channels))[
            ..., legs, :
        ]
        if start == 0:
            rows[..., 1].neg_()
        pieces.append(rows.flatten(-2))
    i = 20
    if variant in RISK:
        pieces.append(x[..., i : i + 8].unflatten(-1, (4, 2))[..., legs, :].flatten(-2))
        i += 8
    if variant in MAP:
        sector = [0, 1, 2, 4, 3, 5, 6, 7, 9, 8]
        rows = x[..., i : i + 40].unflatten(-1, (4, 10))[..., legs, :]
        pieces.append(rows[..., sector].flatten(-2))
    if variant in LEAD:
        pieces.append(x[..., -4:][..., legs])
    mirrored = mirror_condition(x, variant)
    torch.testing.assert_close(mirrored, torch.cat(pieces, -1))
    torch.testing.assert_close(mirror_condition(mirrored, variant), x)


@pytest.mark.parametrize("variant", WIDTH)
def test_collect_and_ppo_replay_frozen_conditions(variant, monkeypatch):
    model, cfg = build(variant)
    env, snap = Impacts(), {}
    args, *_ = collect(
        env,
        model,
        model.initial_state(2),
        env.observation(),
        8,
        "cpu",
        policy_snapshot=snap,
        scene_levels=torch.tensor([0, WALK]),
    )
    obs, state = args[:2]
    done = args[7] | args[8]
    x = obs["foot_condition"]
    assert x.shape == (8, 2, WIDTH[variant])
    assert not x.requires_grad and torch.isfinite(x).all()
    if variant in LEAD:
        labels, logits = obs["_k_targets"], obs["_k_logits"]
        assert labels.shape == logits.shape == (8, 2, 4)
        assert labels[0, 0].tolist() == [0, 0, 0, 1]
        assert labels[:, 1].eq(-1).all() and labels[3:].eq(-1).all()
        torch.testing.assert_close(x[..., -4:], logits.sigmoid())
    else:
        assert "_k_targets" not in obs and "_k_logits" not in obs

    monkeypatch.setattr(model.placement, "feedback", forbidden)
    monkeypatch.setattr(model.placement, "acquire", forbidden)
    # Labels and selections can change between PPO epochs. The issued
    # conditioning vector, including its reflected copy, must not change.
    with torch.no_grad():
        model.placement.path.bias.fill_(3)
        model.placement.event.bias.fill_(-4)
        if variant in LEAD:
            model.placement.lead.bias.fill_(2)
    replay = {k: v for k, v in obs.items() if not k.startswith("_")}
    replay["foothold_map"] = torch.zeros_like(obs["foothold_map"])
    replay["foot_condition"] = x.detach().requires_grad_()
    out, _, reflected = model.sequence(replay, state, done)
    torch.testing.assert_close(out.mean, snap["old_mean"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        out.dist.log_prob(args[2]), args[3], atol=1e-5, rtol=1e-5
    )
    assert not model._actor_condition.requires_grad
    (out.mean.square().mean() + reflected.square().mean()).backward()
    assert replay["foot_condition"].grad is None
    assert all(p.grad is None for p in model.placement.parameters())

    flipped = {**replay, **mirror_obs(replay)}
    flipped["foot_condition"] = mirror_condition(x, variant)
    flipped["lock_route"] = mirror_route(obs["lock_route"]).reshape_as(
        obs["lock_route"]
    )
    with torch.no_grad():
        mirrored, *_ = model.sequence(flipped, state, done)
    torch.testing.assert_close(mirrored.mean, reflected)

    metrics = update(
        model,
        torch.optim.Adam(model.parameters(), lr=2e-5),
        *args,
        **snap,
        cfg=toy_train.build_ppo_config(cfg),
    )
    assert metrics["first_kl"] < 1e-5 and metrics["optimizer_steps"] == 1
    if variant in LEAD:
        assert metrics["k_lead_positive"] == 1
        assert metrics["k_lead_valid"] == 10
        assert model.placement.lead.weight.grad.abs().sum() > 0


def test_warning_loss_changes_only_warning_head():
    model, _ = build("full")
    model(Impacts().observation(), model.initial_state(2))
    logits = model._lead_logits
    labels = torch.zeros_like(logits)
    labels[..., 2] = 1
    lead_loss(logits, labels).backward()
    grads = {name for name, p in model.named_parameters() if p.grad is not None}
    assert grads == {"placement.lead.bias", "placement.lead.weight"}


@torch.no_grad()
def test_frozen_risk_until_reset_but_foot_error_tracks_body_motion():
    model, _ = build("risk")
    env = Impacts()
    obs = env.observation()
    state = model.initial_actor_state(2)
    _, state = model.act(obs, state)
    first = model._actor_condition.clone()
    # Move the reference frame under the lock and change its current cell score.
    obs["odom_pose"][:, 0] += 0.03
    model.placement.path.bias.fill_(-5)
    state[:, 1] = 0
    model.act(obs, state)
    now = model._actor_condition
    torch.testing.assert_close(now[:, 0, 20:], first[:, 0, 20:])
    assert not torch.equal(now[:, 1, 20:], first[:, 1, 20:])
    torch.testing.assert_close(
        now[0, 0, :8:2] - first[0, 0, :8:2], torch.full((4,), -0.5)
    )
    torch.testing.assert_close(now[0, 1, :8], first[0, 1, :8])


@torch.no_grad()
def test_park_no_command_place_has_an_effect_without_fk_correction(monkeypatch):
    obs = Impacts().observation()
    obs.pop("foothold_map")
    obs["step_request"] = torch.tensor([[[11.0, 1.0]] * 4, [[13.0, 1.0]] * 4])
    for stage in ("park", "place"):
        model, _ = build("target", stage)
        monkeypatch.setattr(model.placement, "feedback", forbidden)
        actions, _ = model.act(obs, model.initial_actor_state(2))
        x = model._actor_condition[0]
        if stage == "park":
            assert not x[:, :12].any()
            torch.testing.assert_close(actions[0], actions[1])
        else:
            assert x[:, 8:12].eq(1).all()
            torch.testing.assert_close(x[1, 1:8:2] - x[0, 1:8:2], torch.ones(4))
            assert not torch.allclose(actions[0], actions[1])


@torch.no_grad()
def test_ranking_ablation_does_not_zero_actor_support_or_accept_fake_commands():
    model, _ = build("risk")
    head = model.placement
    obs = Impacts().observation()
    state = model.initial_actor_state(2)
    head.event.bias.fill_(-6).reshape(4, 25)[:, 12] = 6
    head.support.fill_(500)
    _, active = model.act(obs, state)
    assert (active[-1, :, :20].view(-1, 4, 5)[..., 1] != 12).all()
    head.event_ranking = False
    _, ablated = model.act(obs, state)
    assert (ablated[-1, :, :20].view(-1, 4, 5)[..., 1] == 12).all()
    assert (model._actor_condition[..., 21:28:2] > 0.8).all()
    with pytest.raises(ValueError, match="PPO lock"):
        model.act({**obs, "foot_condition": model._actor_condition[0]}, state)
