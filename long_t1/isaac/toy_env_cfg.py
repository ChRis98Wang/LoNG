"""ManagerBasedRLEnvCfg for LoNG-Toy-T1-v0 adapted to current LoNG T1EnvCfg & Newton MJWarp."""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .layout_bank import physical_courses
from .mdp.toy_state import T1ToyState
from .t1_env_cfg import T1EnvCfg, T1SceneCfg, newton_physics, static_box
from .toy_camera import toy_ray_mesh_cfg
from .toy_world import (
    MAX_TOY_BOXES,
    TOY_BUDGET_S,
    ToyFieldSpec,
    course_key,
)


@configclass
class T1ToySceneCfg(T1SceneCfg):
    def configure_course(self, scene_name: str, seed: int, *, random_shapes=False, variant=-1) -> None:
        spec = ToyFieldSpec()
        offsets, boxes, count = physical_courses(scene_name, seed, random_shapes=random_shapes, variant=variant)
        self.env_spacing = spec.lane_spacing * count + 8.0
        self.floor = static_box("Floor", (0.0, 0.0, -0.05), (23.0, spec.lane_spacing * count, 0.10))

        for key in tuple(vars(self)):
            if key.startswith("Obstacle_"):
                delattr(self, key)

        for i in range(count):
            y_off = float(offsets[i])
            for j, box in enumerate(boxes[i]):
                cx, cy, hx, hy, top = (float(v) for v in box)
                if top <= 0.0:
                    continue
                name = f"Obstacle_{i}_{j}"
                setattr(
                    self,
                    name,
                    static_box(name, (cx, cy + y_off, 0.5 * top), (2.0 * hx, 2.0 * hy, top)),
                )


@configclass
class ToyEventsCfg:
    reset_robot = EventTerm(func=mdp.reset_robot, mode="reset")


@configclass
class ToyRewardsCfg:
    stability = RewTerm(func=mdp.stability, weight=1.0)
    navigation = RewTerm(func=mdp.navigation, weight=1.0)


@configclass
class ToyTerminationsCfg:
    failure = DoneTerm(func=mdp.failure)
    success = DoneTerm(func=mdp.success, time_out=True)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class ToyCurriculumCfg:
    terrain_level = CurrTerm(func=mdp.terrain_level)


@configclass
class T1ToyEnvCfg(T1EnvCfg):
    scene: T1ToySceneCfg = T1ToySceneCfg(num_envs=128, env_spacing=200.0)
    events: ToyEventsCfg = ToyEventsCfg()
    rewards: ToyRewardsCfg = ToyRewardsCfg()
    terminations: ToyTerminationsCfg = ToyTerminationsCfg()
    curriculum: ToyCurriculumCfg = ToyCurriculumCfg()

    scene_name: str = "curriculum"
    layout_seed: int = 2026
    episode_length_s: float = max(TOY_BUDGET_S.values())
    toy_start_level: int = 0
    progressive_dr: bool = True
    terminate_on_toy_contact: bool = False
    route_guard_enabled: bool = True
    grid_resolution_m: float = 0.05
    grid_x_bounds_m: tuple[float, float] = (-0.40, 1.60)
    grid_y_bounds_m: tuple[float, float] = (-0.75, 0.75)
    decoder_edge_threshold_m: float = 0.015
    decoder_hazard_threshold_m: float = 0.030
    state_cls: type = T1ToyState

    def __post_init__(self) -> None:
        if (self.grid_resolution_m, self.grid_x_bounds_m, self.grid_y_bounds_m) != (
            0.05,
            (-0.4, 1.6),
            (-0.75, 0.75),
        ):
            raise ValueError("ToF, critic and foot coordinates require the same 5 cm grid")
        super().__post_init__()
        lab = self.settings.get("isaac", {})
        physics = str(lab.get("physics", "newton_mjwarp"))
        if physics == "newton_mjwarp":
            newton = newton_physics(cuda="cuda" in str(self.sim.device))
            njmax = int(self.settings.get("toy", {}).get("scene", {}).get("njmax", 400))
            newton.solver_cfg.njmax = max(njmax, 400)
            self.sim.physics = newton
        toy_scene = self.scene_name or str(
            self.settings.get("toy", {}).get("scene", {}).get("name", "curriculum")
        )
        toy_seed = int(self.layout_seed)
        self.episode_length_s = (
            max(TOY_BUDGET_S.values()) if toy_scene == "curriculum" else TOY_BUDGET_S[toy_scene]
        )
        staged = self.settings.get("toy", {}).get("curriculum", {}).get("staged", False)
        key = course_key(toy_scene, staged)
        scene_settings = self.settings.get("toy", {}).get("scene", {})
        shape_options = dict(random_shapes=scene_settings.get("random_shapes", False),
                             variant=scene_settings.get("layout_variant", -1))
        self.scene.ray_mesh = toy_ray_mesh_cfg(
            scene_name=key,
            layout_seed=toy_seed,
            max_boxes=MAX_TOY_BOXES, **shape_options,
        )
        self.scene.configure_course(key, toy_seed, **shape_options)
