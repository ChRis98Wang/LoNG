"""Numerical checks against the separate policy / mirrored forward passes."""

import copy

import pytest
import torch

from long_t1.model import LoNG, SRUCell, mirror_obs, unroll


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(190)
            yield
    finally:
        torch.set_num_threads(threads)


def observations(t, b):
    dims = {
        "proprio": (47,),
        "goal": (5,),
        "phase": (8,),
        "timing": (2,),
        "grid": (2, 40, 30),
        "terrain": (1, 40, 30),
        "feet": (4, 36),
        "wide": (1, 32, 32),
        "contact": (4,),
        "remaining": (1,),
    }
    obs = {k: torch.randn(t, b, *shape) for k, shape in dims.items()}
    obs["proprio"] *= 0.02
    obs["proprio"][..., 8] = -1
    obs["phase"][:] = torch.tensor([-0.5, 0.866] * 4)
    return obs


def separate(m, obs, state, done):
    flat = {key: value.flatten(0, 1) for key, value in obs.items()}
    mean, policy, y, mid, *aux = m._actor(flat, state[:2], done)
    reflected, mirror, *_ = m._actor(mirror_obs(flat), state[2:4], done)
    value, critics = m._critics(flat, state, done)
    nxt = torch.cat((policy, mirror, critics))
    return mean, value, nxt, m.decoder(y, mid), reflected, *aux


def compare_gradients(model, other, values, expected):
    for actual, ref in zip(values, expected, strict=True):
        torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)
    for result in (values, expected):
        sum(v.square().mean() for v in result if v is not None).backward()
    for (name, p), (key, q) in zip(
        model.named_parameters(), other.named_parameters(), strict=True
    ):
        assert name == key
        torch.testing.assert_close(p.grad, q.grad, rtol=4e-5, atol=3e-6, msg=name)


def test_batched_sru_matches_independent_cell_unroll():
    cell = SRUCell(24, 32)
    ref = copy.deepcopy(cell)
    seq = torch.randn(64, 5, 24)
    state = torch.randn(2, 5, 32)
    done = torch.rand(64, 5) < 0.1
    compare_gradients(
        cell, ref, cell.sequence(seq, state, done), unroll(ref, seq, state, done)
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_joint_actor_preserves_reset_order_and_gradients(enabled):
    m = LoNG(hidden=32, use_risk_field=enabled)
    if enabled:
        with torch.no_grad():
            m.risk_field.residual.weight.normal_(std=0.1)
    obs = observations(5, 3)
    state = torch.randn_like(m.initial_state(3)) * 0.02
    done = torch.zeros(5, 3, dtype=torch.bool)
    done[1, 0] = done[3, 1] = done[4, 2] = True
    ref = copy.deepcopy(m)
    expected = separate(ref, obs, state, done)
    out, terrain, reflected = m.sequence(obs, state, done)
    actual = out.mean, out.value, out.state, terrain, reflected, m._seq_risk_logits
    compare_gradients(m, ref, actual, expected)


@torch.no_grad()
def test_rollout_matches_single_actor_and_mirrored_state():
    m = LoNG(hidden=32, use_risk_field=True)
    obs = {k: v[0] for k, v in observations(1, 3).items()}
    state = torch.randn_like(m.initial_state(3))
    mean, actor = m.act(obs, state[:2])
    _, mirror = m.act(mirror_obs(obs), state[2:4])
    out = m(obs, state)
    torch.testing.assert_close(mean, out.mean)
    torch.testing.assert_close(torch.cat((actor, mirror)), out.state[:4])
