"""CPU validation of compact PFF recurrent collection, replay and export."""

from unittest.mock import Mock

import pytest
import torch

from long_t1.model import mirror_obs
from long_t1.pff import PFF


@pytest.fixture(autouse=True)
def seeded():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            yield
    finally:
        torch.set_num_threads(old)


def observations(t, n):
    shapes = {
        "proprio": (47,),
        "goal": (5,),
        "phase": (8,),
        "timing": (2,),
        "grid": (2, 40, 30),
        "terrain": (1, 40, 30),
        "contact": (4,),
        "feet": (4, 36),
        "remaining": (1,),
        "wide": (1, 32, 32),
    }
    obs = {k: torch.randn(t, n, *shape) * 0.1 for k, shape in shapes.items()}
    obs["timing"][..., 1] = (torch.arange(t)[:, None] + torch.arange(n)) % 3 == 0
    return obs


def test_replay_matches_rollout_across_resets_and_receives_gradients():
    m = PFF()
    obs = observations(17, 3)
    done = torch.zeros(17, 3, dtype=torch.bool)
    done[4, 0] = done[6, 1] = done[7, 1] = done[-1, 2] = True
    state = m.initial_state(3)
    means, values = [], []
    with torch.no_grad():
        for i in range(len(done)):
            if i == 2:
                start = state
            sample = {k: v[i] for k, v in obs.items()}
            out = m(sample, state)
            means.append(out.mean)
            values.append(out.value)
            state = out.state.masked_fill(done[i][None, :, None], 0)
    replay = {k: v[2:] for k, v in obs.items()}
    output, terrain, reflected = m.sequence(replay, start, done[2:])
    logits = m._seq_placement
    torch.testing.assert_close(
        output.mean, torch.stack(means[2:]), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        output.value, torch.stack(values[2:]), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(output.state, state, atol=4e-6, rtol=1e-5)
    assert not output.state[:, 2].any()
    assert terrain.shape == (15, 3, 27, 20) and logits.shape == (15, 3, 150)
    loss = (
        output.mean.square().mean() + reflected.square().mean() + logits.square().mean()
    )
    loss.backward()
    for layer in (
        m.encoder.skip,
        m.field,
        m.cell.residual,
        m.policy_head[-1],
    ):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0


@torch.no_grad()
def test_mirror_and_deployment_are_privilege_free():
    m = PFF()
    obs = {k: v[0] for k, v in observations(1, 4).items()}
    sensor = {k: obs[k] for k in ("grid", "proprio", "goal", "phase", "timing")}
    mirrored = mirror_obs(sensor)
    for k, v in mirror_obs(mirrored).items():
        torch.testing.assert_close(v, obs[k])
    state = m.initial_state(4)
    assert state.shape == (8, 4, 448)
    assert not hasattr(m, "memory") and not hasattr(m, "fuse")
    assert m.policy_head[0].in_features == 460
    assert m.field.out_features == 150
    for i in range(6):
        obs["timing"][:, 1] = i % 2 == 0
        out = m(obs, state)
        action, new = m.act(sensor, state)
        torch.testing.assert_close(action, out.mean)
        torch.testing.assert_close(new[:2], out.state[:2])
        assert new.shape == (2, 4, 448)
        fake = {
            k: torch.full_like(v, float("nan"))
            for k, v in obs.items()
            if k not in sensor
        }
        torch.testing.assert_close(m.act({**sensor, **fake}, state)[0], action)
        state = out.state


def test_action_selection_and_ppo_gradients():
    m = PFF()
    logits = torch.full((1, 150), -10.0)
    logits[0, 100 + 12] = 10.0  # only rear left must avoid the centre
    _, confidence, index = m.select(logits)
    assert index[0, [0, 1, 3]].tolist() == [12, 12, 12]
    assert index[0, 2] != 12 and confidence.min() == 1
    assert not m.select(torch.full_like(logits, 10.0))[1].any()
    y = torch.randn(4, 448, requires_grad=True)
    actions, raw = m._actions(y, {}, None)
    actions.square().mean().backward(retain_graph=True)
    assert y.grad.norm() > 0 and m.field.weight.grad is None
    raw.square().mean().backward()
    assert m.field.weight.grad.norm() > 0


@torch.no_grad()
def test_score_policy_trace_uses_same_condition_as_actor(monkeypatch):
    from long_t1.isaac.placement_trace import PlacementTrace
    from scripts.export_pff import INPUTS, Actor

    m = PFF().eval()
    obs = {k: v[0] for k, v in observations(1, 2).items()}
    obs = {k: v[:1] for k, v in obs.items()}
    trace = PlacementTrace(0, "cpu", score_policy=True)
    state = m.initial_state(1)
    select = Mock(wraps=m.select)
    monkeypatch.setattr(m, "select", select)
    out = m(obs, state, placement_trace=trace)
    assert select.call_count == 1
    train_choice = trace.proposal
    mu, sr = m.act(obs, state[:2], placement_trace=trace)
    assert INPUTS == ("grid", "proprio", "goal", "phase", "timing", "sru")
    assert select.call_count == 2
    exported, sr_exported, logits = Actor(m)(*(obs[k] for k in INPUTS[:-1]), state[:2])
    torch.testing.assert_close(mu, out.mean)
    torch.testing.assert_close(mu, exported)
    torch.testing.assert_close(sr, sr_exported)
    torch.testing.assert_close(trace.proposal, train_choice)
    offsets, weight, idx = m.select(logits)
    torch.testing.assert_close(trace.proposal[0], idx)
    torch.testing.assert_close(trace.proposal[1], weight)
    torch.testing.assert_close(trace.proposal[2], torch.ones_like(weight))
    torch.testing.assert_close(trace.proposal[4], trace.proposal[3] + offsets)


def test_onnx_actor_only(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from scripts.export_pff import LIMIT, export_actor

    output = tmp_path / "test_actor.onnx"
    size, errors = export_actor(PFF(), output, ticks=12)
    assert output.stat().st_size == size < LIMIT and max(errors) < 1e-4
