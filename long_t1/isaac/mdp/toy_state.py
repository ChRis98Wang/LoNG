"""Use the same lanes for reset, geometry, sensing, targets and curriculum."""

import math

import torch

from ..layout_bank import EpisodeLayouts, physical_courses
from ..task import DT
from ..toy_world import (
    ALL_TOY_SCENES,
    BOOTSTRAP_SCENES,
    TOY_BUDGET_S,
    TOY_SCENES,
    course_key,
    scene_stage,
)
from .state import T1State
from .toy_curriculums import FreshToyCurriculum, StagedToyCurriculum, ToyCurriculum
from .toy_dr import tier_for_toy_count


class T1ToyState(T1State):
    def courses(self, settings):
        cfg = self.env.cfg
        self.scene_name = cfg.scene_name
        c = settings["toy"]["curriculum"]
        fixed = self.scene_name != "curriculum"
        staged = bool(c.get("staged", False))
        if fixed:
            self.scenes = (self.scene_name,)
        else:
            self.scenes = ALL_TOY_SCENES if staged else TOY_SCENES
        empty = self.scene_name in BOOTSTRAP_SCENES
        params = {
            "start_level": TOY_SCENES.index(self.scene_name) if fixed and not empty else cfg.toy_start_level,
            "progressive_dr": cfg.progressive_dr,
            "min_window_episodes": c["min_window_episodes"],
            "consecutive_promote": c["consecutive_windows_promote"],
            "consecutive_demote": c["consecutive_windows_demote"],
            "demote_threshold": c["demote_rate_threshold"],
        }
        if staged or empty:
            cls = StagedToyCurriculum
            if c.get("profile") == "fresh12" and not fixed:
                cls = FreshToyCurriculum
                params.update(brake_limit=c["brake_limit"], full_limit=c["full_limit"])
            self.curriculum = cls(
                **params,
                start_stage=scene_stage(self.scene_name) if fixed else c.get("start_stage", "walk"),
                stage_window_episodes=int(c.get("stage_window_episodes", 512)),
                walk_reach_rate=float(c.get("walk_reach_rate", 0.75)),
                walk_max_failure_rate=float(c.get("walk_max_failure_rate", 0.10)),
                brake_settle_rate=float(c.get("brake_settle_rate", 0.85)),
                full_settle_rate=float(c.get("full_settle_rate", 0.85)),
            )
        else:
            self.curriculum = ToyCurriculum(**params)
        self.budgets = torch.tensor(
            [
                round((TOY_BUDGET_S[k] if c["progressive_timeout"] else c["fixed_timeout_s"]) / DT)
                for k in self.scenes
            ],
            device=self.device,
        )
        key = course_key(self.scene_name, staged)
        scene = settings["toy"].get("scene", {})
        randomized = scene.get("random_shapes", False)
        variant = scene.get("layout_variant", -1)
        if randomized:
            self.layouts = EpisodeLayouts(self.num_envs, self.device, key, variant)
        y, boxes, count = physical_courses(key, cfg.layout_seed, random_shapes=randomized, variant=variant)
        offsets = torch.zeros(count, 3)
        offsets[:, 1] = torch.from_numpy(y)
        return offsets, torch.from_numpy(boxes)

    def dr_probabilities(self):
        c = self.curriculum
        if c.progressive_dr and c.stage_name == "walk":
            return 0.0, 0.0
        if c.progressive_dr and c.stage_name == "brake":
            return 0.10, 0.15
        tier = tier_for_toy_count(c.toy_count, progressive_dr=c.progressive_dr)
        return tier.phys_full_prob, tier.vision_heavy_prob

    def sample(self, ids):
        # Resets sample the current stage; existing episodes keep their own absolute goal.
        n = self.levels[ids].numel()
        stage = self.curriculum.stage_name
        yaw = torch.rand(n, device=self.device, generator=self.rng) * 2 - 1
        if stage in ("walk", "brake"):
            low, span, radius = (0.65, 0.40, 0.04) if stage == "walk" else (0.85, 1.0, 0.12)
            x = low + span * torch.rand(n, device=self.device, generator=self.rng)
            yaw *= radius
        else:
            x = torch.full_like(yaw, 3.27)
            yaw *= math.atan2(0.40, 3.27)
        return torch.stack((x, x * yaw.tan(), yaw), -1)

    def record(self, name, ok, settled, clean):
        self.curriculum.record(settled, ok and clean)
