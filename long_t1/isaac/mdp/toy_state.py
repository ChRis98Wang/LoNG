"""Use the same twelve lanes for reset, geometry, sensing, targets and curriculum."""

import math
import torch

from ..task import DT
from ..toy_world import TOY_SCENES, TOY_BUDGET_S, toy_courses
from .state import T1State
from .toy_curriculums import ToyCurriculum
from .toy_dr import tier_for_toy_count


class T1ToyState(T1State):
    def courses(self, settings):
        cfg = self.env.cfg
        self.scene_name = cfg.scene_name
        c = settings["toy"]["curriculum"]
        self.scenes = TOY_SCENES if self.scene_name == "curriculum" else (self.scene_name,)
        start = cfg.toy_start_level if len(self.scenes) > 1 else TOY_SCENES.index(self.scene_name)
        self.curriculum = ToyCurriculum(
            start_level=start,
            progressive_dr=cfg.progressive_dr,
            min_window_episodes=c["min_window_episodes"],
            consecutive_promote=c["consecutive_windows_promote"],
            consecutive_demote=c["consecutive_windows_demote"],
            demote_threshold=c["demote_rate_threshold"],
        )
        self.budgets = torch.tensor(
            [
                round((TOY_BUDGET_S[k] if c["progressive_timeout"] else c["fixed_timeout_s"]) / DT)
                for k in self.scenes
            ],
            device=self.device,
        )
        y, boxes, count = toy_courses(self.scene_name, cfg.layout_seed)
        offsets = torch.zeros(count, 3)
        offsets[:, 1] = torch.from_numpy(y)
        return offsets, torch.from_numpy(boxes)

    def dr_probabilities(self):
        c = self.curriculum
        tier = tier_for_toy_count(c.toy_count, progressive_dr=c.progressive_dr)
        return tier.phys_full_prob, tier.vision_heavy_prob

    def sample(self, ids):
        yaw = (
            torch.rand(self.levels[ids].numel(), device=self.device, generator=self.rng) * 2 - 1
        ) * math.atan2(0.40, 3.27)
        return torch.stack((torch.full_like(yaw, 3.27), 3.27 * yaw.tan(), yaw), -1)

    def record(self, name, ok, settled, clean):
        self.curriculum.record(settled, ok and clean)
