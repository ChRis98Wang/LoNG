import math

import pytest
import torch

from long_t1.model import LoNG, mirror_action, mirror_obs
from long_t1.ppo import PPOConfig, clipped_policy, gae, terrain_loss, update


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield
    torch.set_num_threads(threads)


def observations(t=4, n=3):
    shapes = dict(proprio=(47,), goal=(5,), phase=(8,), timing=(2,), grid=(2, 40, 30),
                  terrain=(1, 40, 30), contact=(4,), wide=(1, 32, 32), remaining=(1,),
                  feet=(4, 36))
    return {k: torch.randn(t, n, *shape) for k, shape in shapes.items()}


def test_gae_bootstraps_only_truncations_and_splits_horizons():
    r = torch.tensor([0., 1., 100.])[:, None, None].expand(-1, 2, 2)
    terminal = torch.zeros((3, 2), dtype=torch.bool)
    timeout = torch.zeros_like(terminal)
    terminal[1, 0] = timeout[1, 1] = True
    v = torch.zeros_like(r)
    bootstrap = torch.zeros_like(r)
    bootstrap[1] = 2
    adv, ret = gae(r, v, bootstrap, terminal, timeout)
    gamma, lam = torch.tensor([.95, .997]), torch.tensor([.95, .97])
    torch.testing.assert_close(adv[1, 0], torch.ones(2))
    torch.testing.assert_close(adv[1, 1], 1 + 2 * gamma)
    torch.testing.assert_close(ret[0], gamma * lam * adv[1])


def test_clipping_does_not_cancel_opposing_advantages():
    ratio = torch.tensor([[1.5]], requires_grad=True)
    loss = clipped_policy(ratio, torch.tensor([[[1., -1.]]]), .2)
    torch.testing.assert_close(loss, torch.tensor([-1.2, 1.5]))
    loss.sum().backward()
    assert ratio.grad.item() == 1.0


def test_mirror_convention():
    x = torch.arange(12, dtype=torch.float32)
    assert mirror_action(x).tolist() == [-3, 4, 5, 0, 1, 2, -9, 10, 11, -6, 7, 8]
    obs = observations()
    reflected = mirror_obs(obs)
    assert torch.equal(reflected["phase"][..., :2], obs["phase"][..., 2:4])
    for k, v in mirror_obs(reflected).items():
        torch.testing.assert_close(v, obs[k])


def test_replay_matches_rollout_across_episode_boundary():
    m = LoNG(hidden=32)
    obs = observations()
    done = torch.zeros((4, 3), dtype=torch.bool)
    done[1, 1] = True
    initial = torch.randn_like(m.initial_state(3))
    out, rec, _ = m.sequence(obs, initial, done)
    assert rec.shape == (4, 3, 27, 20)
    state = initial
    for i in range(4):
        frame = {k: x[i] for k, x in obs.items()}
        transition = m(frame, state)
        torch.testing.assert_close(out.mean[i], transition.mean)
        torch.testing.assert_close(out.value[i], m.values(frame, state))
        public = {k: frame[k] for k in ("proprio", "goal", "grid", "phase", "timing")}
        mean, _ = m.act(public, state[:2])
        torch.testing.assert_close(out.mean[i], mean)
        state = transition.state.masked_fill(done[i, None, :, None], 0.)
    torch.testing.assert_close(out.state, state)
    # No temporal gradient is allowed through the previous episode of env 1.
    obs["proprio"].requires_grad_()
    out, _, _ = m.sequence(obs, initial, done)
    out.mean[3, 1].sum().backward()
    assert obs["proprio"].grad[:2, 1].abs().sum().item() == 0
    assert obs["proprio"].grad[2, 1].abs().sum().item() > 0


def test_reconstruction_includes_hind_wheel_blind_spot():
    target = torch.zeros((2, 3, 1, 40, 30))
    prediction = torch.zeros((2, 3, 27, 20))
    target[..., 0, 8] = .15
    assert terrain_loss(prediction, target) > 0
    prediction[..., 0, 3] = .15
    assert terrain_loss(prediction, target) == 0


def test_ppo_updates_all_parameter_groups():
    m = LoNG(hidden=32)
    initial = m.initial_state(3)
    obs = observations()
    done = torch.zeros((4, 3), dtype=torch.bool)
    with torch.no_grad():
        out, _, _ = m.sequence(obs, initial, done)
        actions = out.dist.sample()
        logp = out.dist.log_prob(actions)
    checked = [m.encoder.skip.weight, m.stability.value_head[-1].weight,
               m.navigation.value_head[-1].weight, m.decoder.memory.weight]
    before = [p.detach().clone() for p in checked]
    stats = update(m, torch.optim.Adam(m.parameters()), obs, initial, actions, logp,
                   out.value, torch.randn_like(out.value), torch.zeros_like(out.value),
                   done, done, PPOConfig(epochs=2, minibatches=2))
    assert all(math.isfinite(v) for v in stats.values())
    assert all(not torch.equal(a, b) for a, b in zip(checked, before))
