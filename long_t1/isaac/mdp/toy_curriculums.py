"""12-level toy curriculum (4 -> 96 toys) with 2-consecutive-window gating."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..toy_world import (
    ALL_TOY_SCENES,
    BOOTSTRAP_STAGES,
    TOY_COUNTS,
    TOY_SCENES,
    scene_stage,
)
from .toy_dr import tier_for_toy_count


@dataclass
class ToyCurriculum:
    """Matches TOY_DISTILL.md / TOY_FMN.md promotion & demotion rules."""

    start_level: int = 0
    min_window_episodes: int = 2048
    consecutive_promote: int = 2
    consecutive_demote: int = 2
    demote_threshold: float = 0.20
    progressive_dr: bool = True

    level: int = field(init=False)
    _window_total: int = field(default=0, init=False)
    _window_reached: int = field(default=0, init=False)
    _window_light_touch: int = field(default=0, init=False)
    _promote_streak: int = field(default=0, init=False)
    _demote_streak: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.level = max(0, min(len(TOY_COUNTS) - 1, int(self.start_level)))

    @property
    def stage_name(self) -> str:
        return scene_stage(self.scene_name)

    @property
    def toy_count(self) -> int:
        return TOY_COUNTS[self.level]

    @property
    def scene_name(self) -> str:
        return TOY_SCENES[self.level]

    def record(self, reached: bool, light_touch_ok: bool) -> int:
        """Record one completed episode at the current level; returns active level."""
        self._window_total += 1
        if reached:
            self._window_reached += 1
        if light_touch_ok:
            self._window_light_touch += 1

        if self._window_total < self.min_window_episodes:
            return self.level

        reach_rate = self._window_reached / self._window_total
        lt_rate = self._window_light_touch / self._window_total
        tier = tier_for_toy_count(self.toy_count, progressive_dr=self.progressive_dr)

        if reach_rate >= tier.reach_target and lt_rate >= tier.light_touch_target:
            self._promote_streak += 1
            self._demote_streak = 0
            if self._promote_streak >= self.consecutive_promote:
                self.level = min(len(TOY_COUNTS) - 1, self.level + 1)
                self._promote_streak = 0
        elif lt_rate < self.demote_threshold:
            self._demote_streak += 1
            self._promote_streak = 0
            if self._demote_streak >= self.consecutive_demote:
                self.level = max(0, self.level - 1)
                self._demote_streak = 0
        else:
            self._promote_streak = 0
            self._demote_streak = 0

        self._window_total = 0
        self._window_reached = 0
        self._window_light_touch = 0
        return self.level


@dataclass
class StagedToyCurriculum(ToyCurriculum):
    """Bootstrap on empty ground. Legacy ToyCurriculum checkpoints keep their exact schema."""

    start_stage: str = "walk"
    stage_window_episodes: int = 512
    walk_reach_rate: float = 0.75
    walk_max_failure_rate: float = 0.10
    brake_settle_rate: float = 0.85
    full_settle_rate: float = 0.85

    def __post_init__(self):
        if self.start_stage not in (*BOOTSTRAP_STAGES, "toys"):
            raise ValueError("start_stage must be walk, brake, full or toys")
        if self.stage_window_episodes < 1 or self.consecutive_promote < 1:
            raise ValueError("positive stage window and promotion streak required")
        for rate in (self.walk_reach_rate, self.brake_settle_rate, self.full_settle_rate):
            if not 0 < rate <= 1:
                raise ValueError("promotion rate must be in (0, 1]")
        if not 0 <= self.walk_max_failure_rate <= 1:
            raise ValueError("walk_max_failure_rate must be in [0, 1]")
        super().__post_init__()
        if self.start_stage != "toys":
            self.level = len(TOY_COUNTS) + BOOTSTRAP_STAGES.index(self.start_stage)

    @property
    def toy_count(self) -> int:
        return TOY_COUNTS[self.level] if self.level < len(TOY_COUNTS) else 0

    @property
    def scene_name(self) -> str:
        return ALL_TOY_SCENES[self.level]

    def record(self, reached: bool, light_touch_ok: bool) -> int:
        """The walk window tracks entry without failure and survival; later windows track holds."""
        if self.stage_name == "toys":
            return super().record(reached, light_touch_ok)
        self._window_total += 1
        self._window_reached += int(reached)
        self._window_light_touch += int(light_touch_ok)
        if self._window_total < self.stage_window_episodes:
            return self.level
        primary = self._window_reached / self._window_total
        qualified = self._window_light_touch / self._window_total
        if self.stage_name == "walk":
            passed = primary >= self.walk_reach_rate and qualified >= 1 - self.walk_max_failure_rate
        else:
            threshold = self.brake_settle_rate if self.stage_name == "brake" else self.full_settle_rate
            passed = primary >= threshold and qualified >= threshold
        self._window_total = self._window_reached = self._window_light_touch = 0
        self._promote_streak = self._promote_streak + 1 if passed else 0
        self._demote_streak = 0
        if self._promote_streak >= self.consecutive_promote:
            self.level = self.level + 1 if self.stage_name != "full" else 0
            self._promote_streak = 0
        return self.level


@dataclass
class FreshToyCurriculum(StagedToyCurriculum):
    """Keep the walking gate, bound empty parking practice, never skip a toy level."""

    brake_limit: int = 16384
    full_limit: int = 32768
    stage_episodes: int = field(default=0, init=False)
    forced_total: int = field(default=0, init=False)

    def __post_init__(self):
        super().__post_init__()
        if min(self.brake_limit, self.full_limit) < self.stage_window_episodes:
            raise ValueError("Parking budgets must allow at least one full window")

    @property
    def stage_limit(self):
        if self.stage_name == "brake":
            return self.brake_limit
        if self.stage_name == "full":
            return self.full_limit
        return 0

    def record(self, reached: bool, light_touch_ok: bool) -> int:
        before = self.level
        self.stage_episodes += 1
        super().record(reached, light_touch_ok)
        # A normal promotion on the final episode always takes precedence.
        if self.level == before and self.stage_limit and self.stage_episodes >= self.stage_limit:
            self.level = before + 1 if self.stage_name == "brake" else 0
            self._promote_streak = self._demote_streak = 0
            self._window_total = self._window_reached = self._window_light_touch = 0
            self.forced_total += 1
        if self.level != before:
            self.stage_episodes = 0
        return self.level


def toy_terrain_level(env, env_ids):
    from .curriculums import terrain_level

    return terrain_level(env, env_ids)
