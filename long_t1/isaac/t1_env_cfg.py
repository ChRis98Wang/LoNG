"""Isaac Lab 3.0 direct workflow configuration for the QYRO T1."""

from dataclasses import field

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from ..run import load_config
from ..task import BUDGET_S
from .camera import attach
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
                PhysxArticulationCfg(enabled_self_collisions=False),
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
class T1EnvCfg(DirectRLEnvCfg):
    """50 Hz policy. Height truth and contacts are reserved for the critics."""

    decimation = 8
    episode_length_s = max(BUDGET_S.values())
    compute_final_obs = True
    action_space = 12
    observation_space = {"proprio": 47, "goal": 5, "phase": 8, "grid": [2, 40, 30], "timing": 2}
    state_space = {
        "clean_proprio": 47,
        "clean_goal": 5,
        "terrain": [1, 40, 30],
        "wide": [1, 32, 32],
        "feet": [4, 36],
        "contact": 4,
        "remaining": 1,
    }
    seed = 2026
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=1 / 400,
        render_interval=decimation,
        physics=newton_physics(True),
    )
    scene: T1SceneCfg = T1SceneCfg(num_envs=128, env_spacing=104.0, replicate_physics=True)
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
        self.sim.dt = 1.0 / hz
        self.decimation = self.sim.render_interval = hz // 50
        if lab["physics"] == "newton_mjwarp":
            self.sim.physics = newton_physics(self.sim.device.startswith("cuda"))
        elif lab["physics"] == "isaacsim_physx":
            self.sim.physics = PhysxCfg()
        else:
            raise ValueError(f"unknown physics {lab['physics']}")
        self.episode_length_s = (
            max(BUDGET_S.values()) if task["scene"] == "curriculum" else BUDGET_S[task["scene"]]
        )
        self.scene.lazy_sensor_update = True
        self.scene.tof_main = attach(self.settings["camera"], depth_mode=lab["depth_mode"])
        self.scene.robot = t1_robot_cfg(r["kp"], r["kd"])
        self.scene.configure_course(task["scene"], lab["layout_seed"])


def make_env_cfg(settings: dict, seed: int) -> T1EnvCfg:
    train = settings["train"]
    return T1EnvCfg(
        settings=settings,
        seed=seed,
        sim=sim_utils.SimulationCfg(device=train["device"]),
        scene=T1SceneCfg(num_envs=train["num_envs"], env_spacing=24.0, replicate_physics=True),
    )
