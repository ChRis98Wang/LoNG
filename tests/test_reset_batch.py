"""Regression for a per-leg geometry table accidentally reset by environment ID."""

import pytest
import torch

from long_t1.isaac.foothold import ToySignals


@pytest.mark.parametrize("batch", [1, 2, 4, 5, 16, 128, 1024])
def test_reset_does_not_change_foot_geometry(batch):
    signals = ToySignals(batch, "cpu", {})
    radii = torch.tensor([0.022, 0.022, 0.07, 0.07])
    signals.reset(torch.arange(batch))
    torch.testing.assert_close(signals.radius, radii)
    signals.events.fill_(3)
    signals.previous_x.fill_(1)
    signals.active.fill_(True)
    selected = torch.tensor([batch - 1])
    signals.reset(selected)
    torch.testing.assert_close(signals.radius, radii)
    assert not signals.active[-1] and signals.active[:-1].all()
    assert signals.events.sum() == 3 * (batch - 1)
    assert signals.previous_x.sum() == batch - 1
