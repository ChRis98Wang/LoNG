"""Headless Isaac Lab 3.0 scene. The collision boxes are also the ToF geometry."""
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import torch

from ..terrain import SCENES, layout

ASSET = Path(__file__).resolve().parents[1] / "assets" / "t1.usda"
LEGS = ("FL", "FR", "RL", "RR")
FEET = [leg + "_FOOT_Link" for leg in LEGS]
WHEELS = [leg + "_FOOT_Joint" for leg in LEGS[2:]]


def specification():
    xml = ET.parse(ASSET.with_suffix(".xml"))
    servos = xml.findall("actuator/position")
    names = [s.get("joint") for s in servos]
    limits = [list(map(float, s.get("ctrlrange").split())) for s in servos]
    home = list(map(float, xml.find("keyframe/key").get("ctrl").split()))
    if len(home) != 12 or names != [f"{leg}_{axis}_Joint" for leg in LEGS
                                    for axis in ("HIP_ROLL", "HIP_PITCH", "KNEE")]:
        raise ValueError("T1 joint specification changed")
    return names, home, limits


def courses(scene, seed):
    """Each level has its own lane. Resets can move between lanes without rebuilding."""
    if scene not in (*SCENES, "curriculum"):
        raise ValueError(f"unknown scene {scene}")
    names = SCENES if scene == "curriculum" else (scene,)
    offsets = torch.zeros(len(SCENES), 3)
    boxes = torch.zeros(len(SCENES), 5, 5)
    for i, name in enumerate(names):
        j = SCENES.index(name)
        offsets[j, 1] = (i - (len(names) - 1) / 2) * 16.
        row = torch.as_tensor(layout(name, seed+j), dtype=torch.float32)
        boxes[j, :len(row)] = row
    return offsets, boxes, len(names)


def scene_config(cfg, offsets, boxes, count):
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    def static(pos, size, identifier):
        return AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + identifier,
            spawn=sim.CuboidCfg(size=size, collision_props=sim.UsdPhysicsCollisionCfg()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos))

    scene = InteractiveSceneCfg(num_envs=cfg["train"]["num_envs"], env_spacing=16.*count+8.)
    scene.floor = static((0., 0., -.05), (23., 16.*count, .10), "Floor")
    for i, level in enumerate(boxes.tolist()):
        for j, (x, y, hx, hy, top) in enumerate(level):
            if top > 0:
                key = f"Obstacle_{i}_{j}"
                setattr(scene, key, static((x, y+offsets[i, 1].item(), top/2),
                                            (hx*2, hy*2, top), key))
    names, home, _ = specification()
    robot = cfg["robot"]
    scene.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim.UsdFileCfg(usd_path=str(ASSET), activate_contact_sensors=True,
                             articulation_props=[NewtonArticulationCfg(self_collision_enabled=False),
                                                 PhysxArticulationCfg(enabled_self_collisions=False)]),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0., 0., .40), joint_pos={**dict(zip(names, home)), **dict.fromkeys(WHEELS, 0.)}),
        actuators={
            "legs": ImplicitActuatorCfg(joint_names_expr=names, stiffness=robot["kp"],
                                        damping=robot["kd"], armature=.002, joint_effort_limit=32.),
            "wheels": ImplicitActuatorCfg(joint_names_expr=WHEELS, stiffness=0., damping=.5),
        })
    scene.contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.)
    return scene


@contextmanager
def launch(cfg):
    """No viewer or renderer. The only camera is the analytic main ToF."""
    from isaaclab.app import launch_simulation
    from isaaclab.physics import PhysicsCfg
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    device = cfg["train"]["device"]
    opts = dict(device=device, device_explicit=True)
    backend = cfg["isaac"]["physics"]
    if backend == "newton_mjwarp":
        phys = NewtonCfg(use_cuda_graph=torch.device(device).type == "cuda",
                         solver_cfg=MJWarpSolverCfg(integrator="implicitfast", iterations=20,
                                                     ls_iterations=50, cone="elliptic",
                                                     use_mujoco_contacts=True, njmax=200))
    elif backend == "isaacsim_physx":
        opts["physics"] = backend
        phys = PhysicsCfg()
    else:
        raise ValueError(f"Unknown Isaac Lab physics {backend}")
    with launch_simulation(cfg=phys, launcher_args=opts) as resolved:
        import isaaclab.sim as sim_utils
        from isaaclab.utils import instantiate
        offsets, boxes, count = courses(cfg["task"]["scene"], cfg["isaac"]["layout_seed"])
        hz = cfg["isaac"]["physics_hz"]
        if hz not in (200, 400, 1000):
            raise ValueError("physics_hz must be 200, 400 or 1000")
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=1./hz, device=device, physics=resolved, render_interval=hz//50))
        try:
            scene = instantiate(scene_config(cfg, offsets, boxes, count))
            sim.reset()
            yield World(sim, scene, offsets.to(device), boxes.to(device), cfg)
        finally:
            sim.stop()
            sim.clear_instance()


class World:
    """Resolve by name, never assume the backend's articulation index order."""
    def __init__(self, sim, scene, offsets, boxes, cfg):
        self.sim, self.scene, self.offsets, self.boxes = sim, scene, offsets, boxes
        self.robot, self.contacts = scene["robot"], scene["contacts"]
        self.substeps = cfg["isaac"]["physics_hz"] // 200
        self.dt = sim.get_physics_dt()
        names, home, limits = specification()
        self.home = boxes.new_tensor(home)
        self.lo, self.hi = boxes.new_tensor(limits).T
        self.legs = [self.robot.joint_names.index(j) for j in names]
        self.wheels = [self.robot.joint_names.index(j) for j in WHEELS]
        self.feet = [self.robot.body_names.index(j) for j in FEET]
        sensors = getattr(self.contacts, "sensor_names", None) or self.contacts.body_names
        self.soles = [sensors.index(j) for j in FEET]
        self.others = [i for i, body in enumerate(sensors) if body not in FEET]
        if "BASELINK" not in sensors or len(self.robot.joint_names) != 14:
            raise RuntimeError(f"Unexpected T1 articulation or contact sensor names {sensors}")
        for key in ("legs", "wheels", "feet", "soles", "others"):
            setattr(self, key, torch.tensor(getattr(self, key), device=boxes.device, dtype=torch.long))
        self.target = self.robot.data.default_joint_pos.torch.clone()
        self.origin = scene.env_origins.clone()
        self.command = self.target.clone()

    def reset(self, ids, levels):
        robot = self.robot
        pose = robot.data.default_root_pose.torch[ids].clone()
        self.origin[ids] = self.scene.env_origins[ids] + self.offsets[levels]
        pose[:, :3] += self.origin[ids]
        self.target[ids] = robot.data.default_joint_pos.torch[ids]
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        robot.write_root_velocity_to_sim_index(
            root_velocity=robot.data.default_root_vel.torch[ids], env_ids=ids)
        robot.write_joint_position_to_sim_index(position=self.target[ids], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(
            velocity=robot.data.default_joint_vel.torch[ids], env_ids=ids)
        self.scene.reset(ids)
        self.sim.forward()

    def advance(self, angles):
        start = self.target[:, self.legs]
        for t in (1, 2, 3, 4):
            self.command[:, self.legs] = torch.lerp(start, angles, .25*t)
            self.robot.actuators.target_command.set_position_index(value=self.command)
            self.scene.write_data_to_sim()
            for _ in range(self.substeps):
                self.sim.step(render=False)
                self.scene.update(self.dt)
        self.target[:, self.legs] = angles
