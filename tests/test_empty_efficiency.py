from types import SimpleNamespace

import pytest
import torch

from long_t1.isaac.task import terrain_targets
from long_t1.placement import Lattice
from long_t1.train import collect
from scripts.bench_empty import fixture


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_flat_fast_path_matches_padded_layout(stage):
    run = fixture(9, "cpu", stage)
    for a, b in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    labels = torch.zeros(9, 4, 25, 3)
    labels[..., 1] = 0.08
    index, valid = Lattice().reference_index(labels)
    assert valid.all() and (index == 12).all()


def test_explicit_height_index_wins_even_with_empty_box_tensor():
    pos = torch.zeros(3, 3)
    pos[:, 2] = 0.4
    out = terrain_targets(
        torch.zeros(3, 0, 5),
        pos,
        torch.zeros(3),
        torch.zeros(3, 4, 3),
        lookup=lambda xy: torch.full_like(xy[..., 0], 0.06),
    )
    assert all((x == 0.06).all() for x in out.values())


@pytest.mark.parametrize("host_ids", [True, False])
def test_success_and_timeout_bootstrap_use_old_observation_and_state(host_ids):
    # Three lanes, including same-tick failure and repeated, disjoint truncations.
    class Env:
        autoreset = True
        t = 0

        def __init__(self):
            self.final_obs = {"grid": torch.zeros(3, 2)}

        def step(self, action):
            self.t += 1
            self.final_obs["grid"].copy_(10 * self.t + torch.arange(3)[:, None])
            reasons = [("timeout", "failure", None), (None, "success", "timeout")][
                self.t - 1
            ]
            info = [
                {"reason": r, **({"env": i} if host_ids else {})}
                for i, r in enumerate(reasons)
                if r
            ][::-1]
            return (
                {"grid": torch.zeros(3, 2)},
                torch.zeros(3, 2),
                torch.tensor([r == "failure" for r in reasons]),
                torch.tensor([r in ("timeout", "success") for r in reasons]),
                info,
            )

    class Model:
        calls = 0

        def __call__(self, obs, state):
            return SimpleNamespace(
                dist=torch.distributions.Normal(torch.zeros(3), torch.ones(3)),
                value=obs["grid"] + state[4],
                state=state + 1,
            )

        def values(self, obs, state):
            self.calls += 1
            return obs["grid"] + state[4]

    model = Model()
    batch, state, _, _ = collect(
        Env(), model, torch.zeros(9, 3, 2), {"grid": torch.zeros(3, 2)}, 2, "cpu"
    )
    assert model.calls == 2  # last state, then every pre-reset bootstrap in one batch
    torch.testing.assert_close(
        batch[6][..., 0], torch.tensor([[11.0, 0.0, 1.0], [1.0, 22.0, 24.0]])
    )
    torch.testing.assert_close(state[4, :, 0], torch.tensor([1.0, 0.0, 0.0]))
