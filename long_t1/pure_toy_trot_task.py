"""Pure LoNG multi-terrain task with:
1. Universal Trot gait guarantee across ALL 7 terrains (diagonal support reward + bound/pace penalty + phase clock).
2. Toy-only precision foothold special handling (route guard + 20ms collision debouncer + EDT foothold shaping).
3. Normal pass curriculum across flat/post/l_wall/u_wall/stairs/mixed + light_touch_ok pass gate on toy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pure_toy_trot_terrain import PURE_BUDGET_S, PURE_SCENES

DT = 0.02


@dataclass(frozen=True)
class UniversalTrotCfg:
    contact_force_threshold_n: float = 5.0
    contact_weight: float = 0.85
    clearance_m: float = 0.055
    clearance_weight: float = 0.45
    trot_support_reward: float = 0.35
    bound_support_penalty: float = 0.50
    pace_support_penalty: float = 0.40


@dataclass(frozen=True)
class ToySpecialFootholdCfg:
    route_guard_enabled: bool = True
    route_guard_weight: float = 0.12
    foothold_edt_shaping_weight: float = 0.35
    collision_event_penalty: float = 1.20
    light_touch_max_events: int = 2
    light_touch_max_peak_n: float = 60.0


def compute_trot_support_patterns_np(force_n: np.ndarray, threshold_n: float = 5.0) -> dict[str, np.ndarray]:
    contact = np.asarray(force_n, dtype=np.float32) > threshold_n
    fl, fr, rl, rr = contact[:, 0], contact[:, 1], contact[:, 2], contact[:, 3]
    trot = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)
    bound = (fl & fr & ~rl & ~rr) | (rl & rr & ~fl & ~fr)
    pace = (fl & rl & ~fr & ~rr) | (fr & rr & ~fl & ~rl)
    return {
        "trot_support": trot,
        "bound_support": bound,
        "pace_support": pace,
    }


def compute_pure_long_rewards_np(
    *,
    distance: np.ndarray,
    heading: np.ndarray,
    speed: np.ndarray,
    tilt: np.ndarray,
    angular: np.ndarray,
    force: np.ndarray,
    slip: np.ndarray,
    gap: np.ndarray,
    phase_stance: np.ndarray,
    phase_swing: np.ndarray,
    action: np.ndarray,
    previous: np.ndarray,
    older: np.ndarray,
    gate: np.ndarray,
    near: np.ndarray,
    failed: np.ndarray,
    standing: np.ndarray,
    is_toy_terrain: np.ndarray,
    toy_edt_risk: np.ndarray | None = None,
    toy_route_guard: np.ndarray | None = None,
    toy_collision_event: np.ndarray | None = None,
    trot_cfg: UniversalTrotCfg = UniversalTrotCfg(),
    toy_cfg: ToySpecialFootholdCfg = ToySpecialFootholdCfg(),
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    moving = (~np.asarray(standing, dtype=bool)).astype(np.float32)
    is_toy = np.asarray(is_toy_terrain, dtype=bool).astype(np.float32)

    desired = np.asarray(phase_stance, dtype=np.float32)
    contact_bin = (force > trot_cfg.contact_force_threshold_n).astype(np.float32)
    match_error = np.abs(contact_bin - desired).mean(axis=1)
    target_clear = trot_cfg.clearance_m * np.asarray(phase_swing, dtype=np.float32)
    miss = np.maximum(target_clear - gap, 0.0).clip(max=0.10).mean(axis=1)

    patterns = compute_trot_support_patterns_np(force, threshold_n=trot_cfg.contact_force_threshold_n)
    trot_bonus = trot_cfg.trot_support_reward * patterns["trot_support"].astype(np.float32) * moving
    bound_pen = trot_cfg.bound_support_penalty * patterns["bound_support"].astype(np.float32) * moving
    pace_pen = trot_cfg.pace_support_penalty * patterns["pace_support"].astype(np.float32) * moving

    accel = np.square(action - 2.0 * previous + older).sum(axis=1)
    size = np.square(action).sum(axis=1)

    stability = (
        1.0
        - 3.0 * tilt
        - 0.045 * np.square(angular).sum(axis=1)
        - trot_cfg.contact_weight * match_error
        - trot_cfg.clearance_weight * miss / 0.05
        + trot_bonus
        - bound_pen
        - pace_pen
        - 0.6 * slip.mean(axis=1)
        - 0.001 * np.maximum(force - 125.0, 0.0).sum(axis=1)
        - 0.01 * accel
        - 0.005 * size
        - 50.0 * failed
    )

    if toy_edt_risk is not None:
        stability = stability - is_toy * toy_cfg.foothold_edt_shaping_weight * np.asarray(toy_edt_risk, dtype=np.float32)
    if toy_collision_event is not None:
        stability = stability - is_toy * toy_cfg.collision_event_penalty * np.asarray(toy_collision_event, dtype=np.float32)

    def _kernel(error: np.ndarray, scale: float) -> np.ndarray:
        return 1.0 / (1.0 + np.square(error / scale))

    position = 0.5 * _kernel(distance, 2.5) + 10.0 * _kernel(distance, 0.25)
    yaw = 0.25 * _kernel(heading, 1.5) + 7.5 * _kernel(heading, 0.1)
    navigation = (
        gate * position
        + near * yaw
        + 2.0 * standing * _kernel(speed, 0.12)
        - 100.0 * failed
        - 0.05 * accel
        - 0.005 * size
    )
    if toy_cfg.route_guard_enabled and toy_route_guard is not None:
        navigation = navigation + is_toy * np.asarray(toy_route_guard, dtype=np.float32)

    channels = DT * np.column_stack((stability, navigation)).astype(np.float32)
    metrics = {
        "phase_match_error": match_error,
        "trot_support": patterns["trot_support"].astype(np.float32),
        "bound_support": patterns["bound_support"].astype(np.float32),
        "pace_support": patterns["pace_support"].astype(np.float32),
    }
    return channels, metrics


@dataclass
class PureMultiTerrainCurriculum:
    window: int = 64
    promote: float = 0.65
    demote: float = 0.20
    level: int = 0
    results: list[bool] = field(default_factory=list)
    per_scene_passes: dict[str, list[bool]] = field(default_factory=lambda: {s: [] for s in PURE_SCENES})

    def record(
        self,
        scene: str,
        arrived: bool,
        *,
        collision_events: int = 0,
        peak_force_n: float = 0.0,
        toy_cfg: ToySpecialFootholdCfg = ToySpecialFootholdCfg(),
    ) -> None:
        if scene not in PURE_SCENES:
            raise ValueError(f"Unknown scene {scene!r}")
        if scene == "toy":
            light_touch_ok = (
                collision_events <= toy_cfg.light_touch_max_events
                and peak_force_n <= toy_cfg.light_touch_max_peak_n
            )
            passed = bool(arrived) and light_touch_ok
        else:
            passed = bool(arrived)

        self.per_scene_passes[scene].append(passed)
        if scene != PURE_SCENES[self.level]:
            return
        self.results.append(passed)
        if len(self.results) >= self.window:
            rate = sum(self.results) / len(self.results)
            self.level = min(
                len(PURE_SCENES) - 1,
                max(0, self.level + int(rate >= self.promote) - int(rate < self.demote)),
            )
            self.results.clear()
