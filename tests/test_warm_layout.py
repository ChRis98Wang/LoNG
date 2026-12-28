"""The warmup validation mask and physical layout split must never diverge."""

import pytest
import test_mixed_env14 as mixed
import torch

from long_t1.isaac.layout_bank import EpisodeLayouts, warmup_holdout

terms = mixed.terms


def test_warmup_draws_and_partial_resets_use_global_ids():
    n = 544
    held = warmup_holdout(n, "cpu")
    assert held.dtype == torch.bool and held.shape == (n,)
    assert held.nonzero().flatten().tolist() == list(range(0, n, 5))
    layouts = EpisodeLayouts(n, "cpu", "toy_l0_4", warmup=True)
    rng = torch.Generator().manual_seed(59)
    layouts.reset(slice(None), 0, rng)
    assert set(layouts.rows[~held].tolist()) == set(range(6))
    assert set(layouts.rows[held].tolist()) == {6, 7}
    for ids in (slice(1, 50, 2), torch.tensor([25, 4, 11, 70, 8]), slice(None)):
        before, shift = layouts.rows.clone(), layouts.shift.clone()
        changed = torch.zeros_like(held)
        changed[ids] = True
        layouts.reset(ids, 0, rng)
        assert torch.equal(layouts.rows != before, changed)
        assert torch.equal(shift[~changed], layouts.shift[~changed])
        assert torch.equal(layouts.variants, layouts.rows)
        assert torch.equal(layouts.rows >= 6, held)


@pytest.mark.parametrize("stage", ["geometry", "predict", None])
def test_fixed_toy_layouts_separate_training_from_validation(terms, stage):
    state = mixed.make(terms, n=100, scene="toy_l0_4")
    cfg = {
        "warmup_gate": {"passed": True},
        "toy": {
            "scene": {"random_shapes": True},
            "curriculum": {
                "staged": True,
                "min_window_episodes": 2,
                "consecutive_windows_promote": 1,
                "consecutive_windows_demote": 2,
                "demote_rate_threshold": 0.20,
                "progressive_timeout": True,
            },
        },
    }
    if stage is not None:
        cfg["warmup_stage"] = stage
    offsets, bank = state.courses(cfg)
    assert state.scenes == ("toy_l0_4",) and not state.mixed
    assert len(offsets) == len(bank) == 8
    layout = state.layouts
    original_bank = bank.clone()
    base = torch.zeros_like(state.origin)
    layout.place(
        slice(None), 0, state.rng, state.origin, base, offsets, state.boxes, bank
    )
    held = warmup_holdout(state.num_envs, "cpu")
    if stage:
        assert torch.equal(layout.rows >= 6, held)
        assert torch.equal(layout.holdout, held)
    else:
        # With only inherited gate metadata, evaluation and normal training
        # retain unrestricted access to the complete layout bank.
        assert layout.holdout is None
        assert (layout.rows[held] < 6).any() and (layout.rows[~held] >= 6).any()
    assert ((state.boxes[..., 4] > 0).sum(1) == 8).all()
    assert torch.equal(bank, original_bank)
    positions = state.boxes[:, :8, :2] + state.origin[:, None, :2]
    world = bank[layout.rows, :8, :2] + offsets[layout.rows, None, :2]
    torch.testing.assert_close(positions, world, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        layout.query_xy(state.boxes[:, :8, :2]), bank[layout.rows, :8, :2]
    )


def test_invalid_layout_bank_fails_closed(terms):
    with pytest.raises(ValueError, match="training and held-out"):
        warmup_holdout(1, "cpu")
    for key, pin in (("toy_l0_4", 2), ("curriculum", -1), ("toy_l1_6", -1)):
        with pytest.raises(ValueError, match="random toy_l0_4"):
            EpisodeLayouts(2, "cpu", key, pin, warmup=True)
    with pytest.raises(ValueError, match="random_shapes"):
        s = mixed.make(terms, n=2, scene="toy_l0_4")
        s.courses(
            {
                "warmup_stage": "geometry",
                "toy": {
                    "scene": {"random_shapes": False},
                    "curriculum": {
                        "min_window_episodes": 2,
                        "consecutive_windows_promote": 1,
                        "consecutive_windows_demote": 2,
                        "demote_rate_threshold": 0.20,
                        "progressive_timeout": True,
                    },
                },
            }
        )
