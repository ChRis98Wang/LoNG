import math

import pytest
import torch

from long_t1.phase import PhaseClock, PhaseConfig


def test_trot_frequency_activity_and_independent_reset():
    clock = PhaseClock(3)
    out = clock.observe()
    assert out.features.shape == (3, 8)
    assert torch.all(out.stance == 1)
    assert torch.all(out.features == 0) and torch.all(out.swing == 0)
    clock.reset([0, 2], phase=[0.0, 0.1], activity=1.0)
    for _ in range(10):
        out = clock.step([True, False, True])
    torch.testing.assert_close(out.phase[:, 0], torch.tensor([0.33, 0.0, 0.43]))
    torch.testing.assert_close(out.phase[:, 0], out.phase[:, 3])
    torch.testing.assert_close(out.phase[:, 1], out.phase[:, 2])
    torch.testing.assert_close(out.features[0, 0:2], -out.features[0, 2:4])
    torch.testing.assert_close(out.features[0, 0:2], torch.tensor([
        math.sin(math.tau * 0.33), math.cos(math.tau * 0.33),
    ]))
    clock.reset(torch.tensor([True, False, False]))
    reset = clock.observe()
    assert reset.activity.tolist() == [0.0, 0.0, 1.0]
    torch.testing.assert_close(reset.phase[2], out.phase[2])
    assert out.activity[0] == 1  # observations are snapshots


def test_offsets_per_leg_duty_and_periodic_stance():
    cfg = PhaseConfig(hind_shift=0.03, right_shift=-0.01, trim=[0, 0, 0, 0.02],
                      duty=[0.50, 0.55, 0.60, 0.65])
    assert cfg.leg_offsets == pytest.approx([0.0, 0.49, 0.53, 0.04])
    clock = PhaseClock(6, cfg)
    clock.reset(phase=[-1e-5, 0.0, 1e-5, 0.5, 0.75, 1.0], activity=1)
    out = clock.observe()
    torch.testing.assert_close(out.stance[[1, 3, 5], 0], torch.full((3,), 0.5))
    assert torch.allclose(out.stance[0], out.stance[2], atol=5e-4)
    assert out.swing[4, 0] == 1 and out.stance[4, 0] == 0
    assert out.swing[1, 2] == 0 and out.stance[1, 2] == 1
    # With no trims and full activity a trot has at least two expected supports.
    clock = PhaseClock(1000)
    clock.reset(phase=torch.arange(1000) / 1000, activity=1)
    stance = clock.observe().stance
    assert stance.sum(-1).min() >= 2 - 1e-6
    torch.testing.assert_close(stance.mean(0), torch.full((4,), 0.60))


def test_start_stop_ramp_holds_last_phase():
    clock = PhaseClock(1)
    for i in range(6):
        assert clock.step(True).activity.item() == pytest.approx((i + 1) / 6)
    for _ in range(6):
        stopped = clock.step(False)
    assert stopped.activity == 0
    assert torch.all(stopped.features == 0)
    assert torch.all(stopped.stance == 1) and torch.all(stopped.swing == 0)
    torch.testing.assert_close(stopped.phase, clock.step(False).phase)


def test_touchdown_sync_bounded_on_rising_edges_only():
    cfg = PhaseConfig(frequency_hz=2, ramp_s=0, sync_gain=1, sync_limit=0.01)
    clock = PhaseClock(4, cfg)
    clock.reset(phase=[0.87, 0.97, 0.2, 0.87])
    free = torch.zeros(4, 4)
    touch = free.clone()
    touch[:, 0] = 1
    clock.step(True, free)
    clock.reset([3], phase=0.91)  # reset invalidates the previous reading
    first = clock.step(True, touch)
    torch.testing.assert_close(first.phase[:, 0], torch.tensor([0.96, 0.04, 0.28, 0.95]))
    second = clock.step(True, touch)
    torch.testing.assert_close((second.phase - first.phase).remainder(1),
                               torch.full((4, 4), 0.04))
    clock.step(True)  # gap in sensor data
    resumed = clock.step(True, touch)
    torch.testing.assert_close((resumed.phase - second.phase).remainder(1),
                               torch.full((4, 4), 0.08))


@pytest.mark.parametrize("kwargs", [
    {"frequency_hz": 0}, {"offsets": [0.5, 0.5]}, {"duty": [0.6, 0.7, 0.6, 1]},
    {"sync_gain": 2}, {"trim": [0, 0, float("nan"), 0]}, {"transition": 0},
])
def test_invalid_phase_settings(kwargs):
    with pytest.raises(ValueError):
        PhaseConfig(**kwargs)


def test_preview_is_read_only_and_matches_next_tick():
    clock = PhaseClock(3, PhaseConfig(hind_shift=.02, right_shift=-.01))
    clock.reset(phase=[.96, .32, .37], activity=.9)
    old = clock.observe()
    desired = [True, True, False]
    future = clock.preview(desired)
    torch.testing.assert_close(old, clock.observe())
    torch.testing.assert_close(future, clock.step(desired))


def test_duty_changes_actor_input_without_changing_clock():
    def sample(duty, enabled=True):
        clock = PhaseClock(1, PhaseConfig(duty=duty, encode_duty=enabled))
        clock.reset(phase=.31, activity=1.)
        return clock.observe()

    torch.testing.assert_close(sample(.60).features, sample(.60, False).features)
    a, b = sample(.56), sample(.64)
    torch.testing.assert_close(a.phase, b.phase)
    assert not torch.allclose(a.features, b.features)
    assert torch.isfinite(a.features).all()
