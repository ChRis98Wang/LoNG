"""Playback must not advance policy memory twice or invent missing probabilities."""

from unittest.mock import Mock

import pytest
import torch

from long_t1.model import LoNG
from long_t1.pff import PFF
from long_t1.placement import MAX_GAP
from long_t1.play_scores import act_with_scores


def _obs():
    return {
        "grid": torch.randn(1, 2, 40, 30),
        "proprio": torch.randn(1, 47),
        "goal": torch.randn(1, 5),
        "phase": torch.tensor([[-1.0, 0.0] * 4]),
        "timing": torch.tensor([[0.0, 1.0]]),
        "odom_pose": torch.randn(1, 3),
        "foothold_map": torch.ones(1, 4, 25, 2),
        "estimated_step": torch.zeros(1, 3),
    }


@torch.no_grad()
def _check(model):
    model.eval()
    obs = _obs()
    state = (
        model.initial_state(1)
        if isinstance(model, PFF)
        else model.initial_actor_state(1)
    )
    trace = Mock()
    expected, next_state = model.act(obs, state)
    calls = []
    handle = model.encoder.register_forward_hook(lambda *_: calls.append(1))
    try:
        action, new, kind, scores, selected = act_with_scores(model, obs, state, trace)
    finally:
        handle.remove()
    assert calls == [1]
    torch.testing.assert_close(action, expected, rtol=0, atol=0)
    torch.testing.assert_close(new, next_state, rtol=0, atol=0)
    if model.locked:
        trace.propose_lock.assert_called_once()
    elif model.placement is not None or isinstance(model, PFF):
        trace.propose.assert_called_once()
    return kind, scores, selected


@pytest.mark.parametrize("method", ["probability", "swing", "clearance"])
@torch.no_grad()
def test_per_foot_predictions_and_rejection(method):
    model = LoNG(32, placement_method=method)
    model.placement.predict.weight.zero_()
    raw = model.placement.predict.bias.reshape(4, -1)
    if method == "clearance":
        raw.fill_(-3)
        raw[1:, 8] = 2
        expected = MAX_GAP * raw.tanh()
    else:
        raw.fill_(2)
        raw[1:, 8] = -3
        if method == "swing":
            raw[1:, 25 + 8] = -2
            raw[0, 8] = -3  # landing is safe but the swing is blocked
            expected = torch.maximum(raw[:, :25].sigmoid(), raw[:, 25:].sigmoid())
        else:
            expected = raw.sigmoid()
    kind, scores, selected = _check(model)
    assert kind == method
    torch.testing.assert_close(scores, expected)
    assert selected.tolist() == [-1, 8, 8, 8]


@pytest.mark.parametrize("mode", ["locked", "spatial"])
@torch.no_grad()
def test_locked_scores_without_stale_index(mode):
    model = LoNG(32, placement_method="probability", foothold_control=mode)
    model.placement.predict.weight.zero_()
    model.placement.predict.bias.fill_(-3)
    if mode == "spatial":
        model.placement.local[-1].weight.zero_()
        model.placement.local[-1].bias.fill_(1.0)
    kind, scores, selected = _check(model)
    assert kind == "probability" and selected is None
    torch.testing.assert_close(
        scores, torch.full((4, 25), -2.0 if mode == "spatial" else -3.0).sigmoid()
    )


@torch.no_grad()
def test_risk_logits_and_missing_heads():
    model = LoNG(32, use_risk_field=True)
    field = model.risk_field
    field.memory.weight.zero_()
    field.memory.bias.copy_(torch.linspace(-3, 3, 540))
    field.shallow.weight.zero_()
    field.shallow.bias.zero_()
    kind, scores, selected = _check(model)
    assert kind == "risk" and selected is None
    torch.testing.assert_close(scores, field.memory.bias.reshape(27, 20).sigmoid())
    field.enabled = False
    assert _check(model) == ("none", None, None)
    assert _check(LoNG(32, placement_method="direct")) == ("none", None, None)
    assert _check(LoNG(32)) == ("none", None, None)
    with pytest.raises(ValueError, match="one environment"):
        act_with_scores(model, _obs(), model.initial_actor_state(2))


@torch.no_grad()
def test_pff_uses_rear_wheel_path_and_single_state_update():
    model = PFF()
    model.field.bias.fill_(-3)
    model.field.bias[100:125] = 3
    model.field.bias[200:225] = 2
    kind, scores, selected = _check(model)
    assert kind == "pff15"
    torch.testing.assert_close(
        scores, torch.tensor([3.0, -3.0, 2.0, -3.0])[:, None].expand(4, 25).sigmoid()
    )
    assert selected.tolist() == [-1, 12, -1, 12]
