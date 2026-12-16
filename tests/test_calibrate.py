from pathlib import Path
import numpy as np

from long_t1.calibrate import reference, trial
from long_t1.phase import PhaseClock
from long_t1.run import load_config


def test_ik_is_periodic_and_keeps_left_right_trot_offsets():
    clock = PhaseClock(1)
    clock.reset(phase=.2, activity=1.)
    first = reference(clock.observe(), clock.cfg, .2).reshape(4, 3)
    clock.reset(phase=.7, activity=1.)
    other = reference(clock.observe(), clock.cfg, .2).reshape(4, 3)
    np.testing.assert_allclose(first[[1, 0, 3, 2]], other, atol=1e-5)
    assert np.isfinite(first).all()


def test_quick_calibration_has_four_loaded_contacts():
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/t1.toml')
    result = trial(cfg, -.03, duration=1.5)
    assert not result["failed"] and result["forward_m"] > 0.08
    assert result["seconds"] == 1.5
    assert all(result[f"touches_{leg}"] > 0 for leg in ("FL", "FR", "RL", "RR"))
