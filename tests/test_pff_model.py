"""CPU validation of compact PFF recurrent collection, replay and export."""

import pytest
import torch

from long_t1.pff import BANK, PFF, RECENT, ROW, SLOTS, _bank, _mirror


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
        "estimated_step": (3,),
    }
    obs = {k: torch.randn(t, n, *shape) * 0.1 for k, shape in shapes.items()}
    obs["timing"][..., 1] = (torch.arange(t)[:, None] + torch.arange(n)) % 3 == 0
    obs["estimated_step"] *= 0.04
    return obs


@torch.no_grad()
def test_pff_cold_start_rejects_unsupervised_field_and_restores_checkpoint():
    model = PFF()
    y = torch.randn(32, model.field.in_features) * 7
    mean, logits = model._actions(y)
    assert not logits.any() and not model.select(logits)[1].any()
    torch.testing.assert_close(mean, model.policy_head(torch.cat((y, y.new_zeros(32, 12)), -1)))
    model.field.bias.fill_(-4.0)
    restored = PFF()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert (restored.select(restored.field(y))[1] == 1).all()
    torch.testing.assert_close(restored._actions(y)[0], model._actions(y)[0])


def test_replay_matches_rollout_across_resets_and_receives_gradients():
    m = PFF()
    # Exercise nonconstant scores, as after geometry training.
    with torch.no_grad():
        m.field.weight.normal_(0, 0.03)
    obs = observations(17, 3)
    done = torch.zeros(17, 3, dtype=torch.bool)
    done[4, 0] = done[6, 1] = done[7, 1] = done[-1, 2] = True
    state = m.initial_state(3)
    means, values, routes = [], [], []
    with torch.no_grad():
        for i in range(len(done)):
            if i == 2:
                start = state
            sample = {k: v[i] for k, v in obs.items()}
            out = m(sample, state)
            means.append(out.mean)
            values.append(out.value)
            routes.append(m._pff_routes)
            state = out.state.masked_fill(done[i][None, :, None], 0)
    replay = {k: v[2:] for k, v in obs.items()}
    replay["pff_routes"] = torch.stack(routes[2:])
    output, terrain, reflected = m.sequence(replay, start, done[2:])
    logits = m._seq_pff_logits
    torch.testing.assert_close(output.mean, torch.stack(means[2:]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(output.value, torch.stack(values[2:]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(output.state, state, atol=4e-6, rtol=1e-5)
    assert not output.state[:, 2].any()
    assert terrain.shape == (15, 3, 27, 20) and logits.shape == (15, 3, 250)
    loss = output.mean.square().mean() + reflected.square().mean() + logits.square().mean()
    loss.backward()
    for layer in (
        m.encoder.skip,
        m.field,
        m.memory.embed,
        m.memory.blocks[0].pose_query,
        m.memory.blocks[1].key_value,
        m.fuse,
        m.policy_head[-1],
    ):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0


@torch.no_grad()
def test_mirror_and_deployment_are_privilege_free():
    m = PFF()
    obs = {k: v[0] for k, v in observations(1, 4).items()}
    sensor = {k: obs[k] for k in ("grid", "proprio", "goal", "phase", "timing", "estimated_step")}
    mirrored = _mirror(sensor)
    torch.testing.assert_close(
        mirrored["estimated_step"], obs["estimated_step"] * torch.tensor([1, -1, -1])
    )
    for k, v in _mirror(mirrored).items():
        torch.testing.assert_close(v, obs[k])
    state = m.initial_state(4)
    for i in range(6):
        obs["timing"][:, 1] = i % 2 == 0
        out = m(obs, state)
        action, new = m.act(sensor, state)
        torch.testing.assert_close(action, out.mean)
        torch.testing.assert_close(new[:2], out.state[:2])
        torch.testing.assert_close(_bank(new[8:]), _bank(out.state[8:]))
        fake = {k: torch.full_like(v, float("nan")) for k, v in obs.items() if k not in sensor}
        torch.testing.assert_close(m.act({**sensor, **fake}, state)[0], action)
        state = out.state


@torch.no_grad()
def test_full_bank_protects_recent_and_replays_evictions():
    m = PFF()
    bank = torch.zeros(2, BANK)
    rows = bank[:, : SLOTS * ROW].reshape(2, SLOTS, ROW)
    rows[..., :-5].normal_()
    rows[..., -2] = torch.arange(SLOTS) + 1
    rows[..., -1] = 0.5
    rows[:, : RECENT - 1, -1] = 0.0
    rows[:, 118, -1] = 0.01
    start = bank.clone()
    x = torch.randn(2, 12, 286)
    delta = torch.randn(2, 12, 3) * 0.004
    fresh = torch.zeros(2, 12, dtype=torch.bool)
    fresh[0, ::3] = fresh[1, 1::4] = True
    done = torch.zeros_like(fresh)
    routes, reads = [], []
    for i in range(12):
        read, bank, route = m.memory.step(x[:, i], bank, delta[:, i], fresh[:, i])
        routes.append(route)
        reads.append(read)
    routes = torch.stack(routes, 1)
    assert routes[0, 0] == routes[1, 1] == 118
    assert (routes[~fresh] == -1).all()
    replay, new = m.memory.replay(x, start, delta, fresh, done, routes)
    torch.testing.assert_close(replay, torch.stack(reads, 1), atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(new, bank, atol=3e-6, rtol=1e-5)


def test_onnx_actor_only(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from scripts.export_pff import LIMIT, export_actor

    output = tmp_path / "test_actor.onnx"
    size, errors = export_actor(PFF(), output, ticks=12)
    assert output.stat().st_size == size < LIMIT and max(errors) < 1e-4
