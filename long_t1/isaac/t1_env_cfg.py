"""Isaac Lab 3.1 manager-based workflow configuration for the QYRO T1 (Newton MJWarp only)."""

from dataclasses import field

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from ..run import load_config
from ..task import BUDGET_S
from . import mdp
from .camera import attach, ray_mesh_cfg
from .world import ASSET, WHEELS, courses, specification


def t1_robot_cfg(kp: float, kd: float) -> ArticulationCfg:
    names, home, _ = specification()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSET),
            activate_contact_sensors=True,
            articulation_props=[
                NewtonArticulationCfg(self_collision_enabled=False),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.40), joint_pos={**dict(zip(names, home)), **dict.fromkeys(WHEELS, 0.0)}
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=names, stiffness=kp, damping=kd, armature=0.002, joint_effort_limit=32.0
            ),
            "wheels": ImplicitActuatorCfg(joint_names_expr=WHEELS, stiffness=0.0, damping=0.5),
        },
    )


def static_box(name: str, pos: tuple, size: tuple) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(size=size, collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


@configclass
class T1SceneCfg(InteractiveSceneCfg):
    """All colliders are local to each clone, without external asset downloads."""

    floor: AssetBaseCfg = static_box("Floor", (0.0, 0.0, -0.05), (23.0, 16.0, 0.10))
    robot: ArticulationCfg = t1_robot_cfg(80.0, 4.0)
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        update_period=0.0,
    )
    ray_mesh: AssetBaseCfg | None = None
    tof_main: RayCasterCameraCfg | None = None

    def configure_course(self, scene_name: str, seed: int):
        offsets, boxes, count = courses(scene_name, seed)
        self.env_spacing = 16.0 * count + 8.0
        self.floor = static_box("Floor", (0.0, 0.0, -0.05), (23.0, 16.0 * count, 0.10))
        for key in tuple(vars(self)):
            if key.startswith("Obstacle_"):
                delattr(self, key)
        for i, level in enumerate(boxes.tolist()):
            for j, (x, y, hx, hy, top) in enumerate(level):
                if top > 0:
                    key = f"Obstacle_{i}_{j}"
                    pos = (x, y + offsets[i, 1].item(), top / 2)
                    setattr(self, key, static_box(key, pos, (hx * 2, hy * 2, top)))


def newton_physics(cuda: bool):
    return NewtonCfg(
        use_cuda_graph=cuda,
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast",
            iterations=20,
            ls_iterations=50,
            cone="elliptic",
            use_mujoco_contacts=True,
            njmax=200,
        ),
    )


@configclass
class CommandsCfg:
    goal = mdp.NavigationGoalCfg()


@configclass
class ActionsCfg:
    joint_pos = mdp.T1JointPositionActionCfg(asset_name="robot")


@configclass
class ObservationsCfg:
    """Preserve named modalities and image axes instead of flattening the inputs."""

    @configclass
    class PolicyCfg(ObsGroup):
        proprio = ObsTerm(func=mdp.snapshot, params={"key": "proprio"})
        goal = ObsTerm(func=mdp.snapshot, params={"key": "goal"})
        phase = ObsTerm(func=mdp.snapshot, params={"key": "phase"})
        grid = ObsTerm(func=mdp.snapshot, params={"key": "grid"})
        timing = ObsTerm(func=mdp.snapshot, params={"key": "timing"})

        def __post_init__(self):
            self.concatenate_terms = False
            self.enable_corruption = True

    @configclass
    class CriticCfg(ObsGroup):
        clean_proprio = ObsTerm(func=mdp.snapshot, params={"key": "clean_proprio"})
        clean_goal = ObsTerm(func=mdp.snapshot, params={"key": "clean_goal"})
        terrain = ObsTerm(func=mdp.snapshot, params={"key": "terrain"})
        wide = ObsTerm(func=mdp.snapshot, params={"key": "wide"})
        feet = ObsTerm(func=mdp.snapshot, params={"key": "feet"})
        contact = ObsTerm(func=mdp.snapshot, params={"key": "contact"})
        remaining = ObsTerm(func=mdp.snapshot, params={"key": "remaining"})

        def __post_init__(self):
            self.concatenate_terms = False
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    reset_robot = EventTerm(func=mdp.reset_robot, mode="reset")


@configclass
class RewardsCfg:
    stability = RewTerm(func=mdp.stability, weight=1.0)
    navigation = RewTerm(func=mdp.navigation, weight=1.0)


@configclass
class TerminationsCfg:
    failure = DoneTerm(func=mdp.failure)
    success = DoneTerm(func=mdp.success, time_out=True)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    terrain_level = CurrTerm(func=mdp.terrain_level)


@configclass
class T1EnvCfg(ManagerBasedRLEnvCfg):
    """50 Hz policy. Height truth and contacts are reserved for the critics."""

    decimation = 8
    episode_length_s = max(BUDGET_S.values())
    compute_final_obs = True
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    seed = 2026
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1 / 400,
        render_interval=decimation,
        physics=newton_physics(True),
    )
    scene: T1SceneCfg = T1SceneCfg(num_envs=128, env_spacing=104.0)
    settings: dict = field(default_factory=load_config)

    def __post_init__(self):
        r, task, lab = (self.settings[k] for k in ("robot", "task", "isaac"))
        if lab["camera_name"] != "tof_main":
            raise ValueError("T1 uses only the head-mounted tof_main")
        if lab["warmup"] and task["scene"] != "flat":
            raise ValueError("--warmup requires --scene flat. Use --no-warmup for curriculum.")
        hz = lab["physics_hz"]
        if hz not in (200, 400, 500, 1000):
            raise ValueError("Supported simulation frequencies: 200, 400, 500, 1000 Hz")
        if lab["physics"] != "newton_mjwarp":
            raise ValueError(f"PhysX is disabled; only newton_mjwarp is allowed (got {lab['physics']!r})")
        self.sim.dt = 1.0 / hz
        self.decimation = self.sim.render_interval = hz // 50
        self.sim.physics = newton_physics(self.sim.device.startswith("cuda"))
        self.episode_length_s = (
            max(BUDGET_S.values()) if task["scene"] == "curriculum" else BUDGET_S[task["scene"]]
        )
        self.actions.joint_pos.interpolate = hz != 500
        self.actions.joint_pos.action_scale = tuple(r["action_scale"])
        self.actions.joint_pos.lift_bias_m = r["lift_bias_m"]
        self.scene.ray_mesh = ray_mesh_cfg(task["scene"], lab["layout_seed"])
        self.scene.lazy_sensor_update = True
        self.scene.tof_main = attach(self.settings["camera"], depth_mode=lab["depth_mode"])
        self.scene.robot = t1_robot_cfg(r["kp"], r["kd"])
        if "toy" not in self.settings:
            self.scene.configure_course(task["scene"], lab["layout_seed"])
        if "toy" in self.settings or "toy_special" in self.settings:
            self.scene.contact_sensor.history_length = self.decimation
            self.scene.contact_sensor.filter_shape_prim_expr = ["{ENV_REGEX_NS}/Floor.*"]
            self.observations.critic.clean_grid = ObsTerm(func=mdp.snapshot, params={"key": "clean_grid"})
            if "pff" in self.settings:
                self.observations.policy.estimated_step = ObsTerm(func=mdp.snapshot, params={"key": "estimated_step"})
                self.observations.critic.pff_labels = ObsTerm(func=mdp.snapshot, params={"key": "pff_labels"})
                self.observations.critic.pff_valid = ObsTerm(func=mdp.snapshot, params={"key": "pff_valid"})
            elif "placement" in self.settings:
                control = self.settings.get("foothold_control", "free")
                if control in ("locked", "spatial"):
                    self.observations.policy.odom_pose = ObsTerm(func=mdp.snapshot, params={"key": "odom_pose"})
                if self.settings.get("leg_trial") == "precision":
                    self.observations.policy.step_request = ObsTerm(
                        func=mdp.snapshot, params={"key": "step_request"}
                    )
                if control == "spatial":
                    self.observations.policy.foothold_map = ObsTerm(
                        func=mdp.snapshot, params={"key": "foothold_map"}
                    )
                self.observations.critic.placement_labels = ObsTerm(
                    func=mdp.snapshot, params={"key": "placement_labels"}
                )
            if "toy" in self.settings and self.settings["ppo"].get("risk_field", 0.25) > 0:
                self.observations.critic.hazard = ObsTerm(func=mdp.snapshot, params={"key": "hazard"})


def make_env_cfg(settings: dict, seed: int) -> T1EnvCfg:
    train = settings["train"]
    return T1EnvCfg(
        settings=settings,
        seed=seed,
        sim=sim_utils.SimulationCfg(device=train["device"]),
        scene=T1SceneCfg(num_envs=train["num_envs"], env_spacing=24.0),
    )
