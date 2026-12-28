"""True sequence boundaries, training/eval isolation and old-schema rejection."""

import pytest
import torch

from long_t1.fmn_odom import FmnOdomGRU
from long_t1.fmn_supervision import STEPS, FmnSupervisor, scheduled_lr
from long_t1.isaac import precision_train
from long_t1.odom_runtime import FMN_SCHEMA, SCHEMA, OdomRuntime


def supervisor():
    torch.manual_seed(314)
    model = FmnOdomGRU().eval()
    rt = OdomRuntime(model, 3, 0, schema=FMN_SCHEMA)
    rt.defer_shadow = True
    return FmnSupervisor(rt)


def collect(s, poison=False):
    n = s.n
    xy = torch.zeros(n, 3)
    yaw = torch.zeros(n)
    s.runtime.last_features = torch.zeros(n, 47)
    s.observe(xy, yaw, torch.arange(n))
    for i in range(STEPS):
        if i % 64 == 0:
            s.begin()
        rt = s.runtime
        rt.last_features = torch.randn(n, 47, requires_grad=True)
        rt.last_analytic = torch.randn(n, 3) * 0.002
        xy = xy + 0.002
        if poison:
            xy[-1, 0] += 0.1
        s.observe(xy, yaw, None)
        if i in (52, 254, STEPS - 1):
            rt.reset([1])
            s.observe(xy, yaw, [1])
        if i % 64 == 63 and i + 1 < STEPS:
            assert s.update() == {"odo_buffer_steps": i + 1}
    assert all(not v.requires_grad for row in s.samples for v in row)
    return s.update()


def test_real_512_step_update_holdout_and_recurrent_cut():
    a = supervisor()
    metrics = collect(a)
    assert metrics["odo_steps"] == 512 and metrics["odo_optimizer_steps"] == 8
    assert metrics["odo_grad"] > 0 and metrics["odo_n_100"] == 412
    assert a.runtime.model.training
    assert a.start is None and not a.runtime.hidden.requires_grad
    assert not a.runtime.hidden[:, 1].any() and a.runtime.hidden[:, 0].any()
    a.begin()
    assert not a.start.requires_grad
    b = supervisor()
    altered = collect(b, poison=True)
    assert altered["odo_gru_xy_100_m"] > metrics["odo_gru_xy_100_m"]
    torch.testing.assert_close(
        a.runtime.model.state_dict(), b.runtime.model.state_dict()
    )
    assert scheduled_lr(0) == pytest.approx(4e-4)
    assert scheduled_lr(6000 * 128 - 1) == pytest.approx(1e-5)
    assert a.metadata()["schema"] == FMN_SCHEMA


def test_reject_old_residual_park_even_with_same_actor():
    cfg = precision_train.settings(
        precision_train.parse(["--root", "tmp", "--stage", "place"])
    )
    old = {"config": {"gru_odom": {"schema": SCHEMA}}}
    with pytest.raises(ValueError, match="fresh FMN Park"):
        precision_train.transfer(cfg, None, old)


def test_first_physical_step_is_supervised_and_no_terminal_frame_leaks():
    s = supervisor()
    rt = s.runtime
    rt.last_features = torch.zeros(3, 47)
    rt.last_analytic = torch.zeros(3, 3)
    p = torch.zeros(3, 3)
    yaw = torch.zeros(3)
    s.observe(p, yaw, torch.arange(3))
    s.begin()
    for t in range(1, 4):
        rt.last_features.fill_(t)
        p[:, 0] += 0.004
        s.observe(p, yaw, None)
        if t == 2:
            rt.reset([1])
            p[1, 0] = -1.0
            rt.last_features[1] = 0.0
            s.observe(p, yaw, [1])
    assert s.samples[0][4].all() and not s.samples[0][2].any()
    torch.testing.assert_close(s.samples[1][2][:, 0], torch.full((3,), 0.004))
    assert s.samples[2][4].tolist() == [False, True, False]
    assert s.samples[2][0][:, 0].tolist() == [2, 0, 2]
    assert not s.samples[2][2][1].any() and not s.samples[2][3][1].any()
    assert s.pending[2][1, 0].item() == pytest.approx(0.004, abs=1e-6)
