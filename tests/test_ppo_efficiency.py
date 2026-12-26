"""Preserve clipping, telemetry and failure handling when batching norm checks."""

import pytest
import torch

from long_t1.ppo import _clip_groups


@pytest.fixture(autouse=True, params=["native", "legacy"])
def split_clipping_api(request, monkeypatch):
    if request.param == "legacy":
        monkeypatch.delattr(torch.nn.utils, "get_total_norm", raising=False)
        monkeypatch.delattr(torch.nn.utils, "clip_grads_with_norm_", raising=False)


def _groups():
    def parameter(grad):
        p = torch.nn.Parameter(torch.zeros(2))
        if grad is not None:
            p.grad = torch.tensor(grad)
        return p

    return {
        "actor": [parameter([3.0, 4.0]), parameter([0.0, 2.0])],
        "decoder": [parameter([0.2, 0.1])],
        "risk_field": [parameter([4.0, 5.0]), parameter(None)],
        "placement": [],
        "frozen": [parameter(None)],
        "stability": [parameter([0.0, 0.0])],
        "navigation": [parameter([-60.0, 80.0])],
    }


def test_group_norms_grads_and_adam_match_independent_clipping():
    expected, actual = _groups(), _groups()
    reference = {
        name: torch.nn.utils.clip_grad_norm_(params, 0.9, error_if_nonfinite=True)
        for name, params in expected.items()
        if params
    }
    norms = _clip_groups(actual, 0.9)
    assert set(norms) == {"actor", "decoder", "risk_field", "stability", "navigation"}
    for key, norm in norms.items():
        assert torch.equal(norm, reference[key])

    def step(groups):
        params = [p for group in groups.values() for p in group]
        optimizer = torch.optim.Adam(params, lr=2e-5)
        optimizer.step()
        return [p.grad for p in params], params, optimizer.state_dict()

    torch.testing.assert_close(step(expected), step(actual), rtol=0, atol=0)


@pytest.mark.parametrize("bad_grad", [float("inf"), float("-inf"), float("nan"), 1e38])
def test_abort_before_gradient_mutation_on_nonfinite_norm(bad_grad):
    groups = _groups()
    groups["navigation"][0].grad.fill_(bad_grad)
    before = groups["actor"][0].grad.clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        _clip_groups(groups, 0.9)
    assert torch.equal(groups["actor"][0].grad, before)
    assert _clip_groups({"empty": [], "frozen": groups["frozen"]}, 0.9) == {}
