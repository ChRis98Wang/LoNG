"""Goal sampling with one absolute course-frame target per episode."""

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from ...task import BUDGET_S
from ..task import sample_goals
from .state import T1State


class NavigationGoal(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        state_cls = getattr(env.cfg, "state_cls", T1State)
        self.state = state_cls(env)

    @property
    def command(self) -> torch.Tensor:
        return self.state.goals

    def _resample_command(self, env_ids):
        state = self.state
        state.goals[env_ids] = sample_goals(state.levels[env_ids], generator=state.rng, warmup=state.warmup)

    def _update_metrics(self):
        # Episode statistics use the pre-reset state in the curriculum term.
        pass

    def _update_command(self):
        # The goal stays fixed in the lane. The observation term rotates it into the body frame.
        pass


@configclass
class NavigationGoalCfg(CommandTermCfg):
    class_type: type = NavigationGoal
    # Only the next episode can resample a navigation goal.
    resampling_time_range = (max(BUDGET_S.values()) + 1.0,) * 2
