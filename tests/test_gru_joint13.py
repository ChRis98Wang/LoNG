"""A zero-gain joint run can compute GRU states during supervision only."""

import copy
from unittest.mock import patch

import torch

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.odom_runtime import OdomRuntime
from long_t1.odom_supervision import OdomSupervisor


def test_shadow_replay_matches_online_across_steps_and_resets():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(153)
        online = OdomRuntime(ResidualOdomGRU(), 4, 0)
    runtime = OdomRuntime(copy.deepcopy(online.model), 4, 0)
    runtime.defer_shadow = True
    trainers = [OdomSupervisor(r) for r in (online, runtime)]
    rng = torch.Generator().manual_seed(141)
    active = torch.ones(4, dtype=torch.bool)
    pos, yaw = torch.zeros(4, 3), torch.zeros(4)
    resets = {
        0: torch.arange(4),
        37: torch.tensor([2]),
        64: torch.tensor([0, 3]),
        128: torch.tensor([1]),
        199: torch.tensor([0]),
    }

    def reset(ids):
        pos[ids] = 0
        yaw[ids] = 0
        for trainer in trainers:
            trainer.runtime.reset(ids)
            trainer.observe(pos, yaw, ids)

    reset(resets[0])
    with patch.object(runtime.model, "step", wraps=runtime.model.step) as step:
        for tick in range(256):
            if tick % 64 == 0:
                for trainer in trainers:
                    trainer.begin()
            sensors = torch.randn(4, 44, generator=rng)
            stance = torch.rand(4, 4, generator=rng)
            motion = 0.004 * torch.randn(4, 3, generator=rng)
            turn = 0.005 * torch.randn(4, generator=rng)
            for trainer in trainers:
                assert (
                    trainer.runtime.correct(sensors, stance, yaw, motion, turn, active)
                    is None
                )
            pos += motion
            pos[:, 0] += 0.001
            yaw += turn
            for trainer in trainers:
                trainer.observe(pos, yaw, None)
            if tick + 1 in resets:
                reset(resets[tick + 1])
            if (tick + 1) % 64 == 0:
                first, second = [trainer.update() for trainer in trainers]
                torch.testing.assert_close(second, first, rtol=1e-5, atol=1e-6)
                if (tick + 1) % 128 == 0:
                    torch.testing.assert_close(runtime.hidden, online.hidden)
                    assert not runtime.hidden.requires_grad
                    if tick == 127:
                        assert not runtime.hidden[:, 1].any()
        assert not step.called
        torch.testing.assert_close(trainers[0].checkpoint(), trainers[1].checkpoint())
        assert trainers[1].updates == 2
        # A live correction must still use the per-tick inference path.
        runtime.gain = 1
        assert runtime.correct(sensors, stance, yaw, motion, turn, active) is not None
        step.assert_called_once()
