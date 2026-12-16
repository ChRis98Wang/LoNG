"""T1 episode placement and actuator state reset, run by EventManager."""

import torch

from ...terrain import SCENES
from .state import indices, task_state


def reset_robot(env, env_ids):
    state = task_state(env)
    ids = indices(env, env_ids)
    robot = env.scene["robot"]
    if state.scene_name == "curriculum":
        level = state.curriculum.level
    else:
        level = SCENES.index(state.scene_name)
    state.levels[ids] = level
    state.origin[ids] = env.scene.env_origins[ids] + state.offsets[level]
    state.boxes = state._courses[state.levels]
    if state.scene_name == "flat":
        state.boxes = state.boxes[:, :0]

    data = robot.data
    pose = data.default_root_pose.torch[ids].clone()
    pose[:, :3] += state.origin[ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch[ids], env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=data.default_joint_vel.torch[ids], env_ids=ids)
    if state.auto_reset:
        # ManagerBasedEnv.reset handles explicit resets. Auto reset needs
        # fresh forward kinematics for the very first foot observations.
        env.sim.forward()
    elif len(ids) == env.num_envs:
        state._obs = None
        state.camera.restart()
        # The base reset(seed=...) seeds the CPU generator. Drawing from its
        # stream keeps unseeded resets distinct and explicit seeds reproducible.
        seed = torch.randint(0, 2**31 - 1, (), device="cpu").item()
        state.rng.manual_seed(seed)
        state.camera.rng.manual_seed(seed + 1)

    state.camera.reset(ids)
    state.clock.reset(ids, phase=state.robot_cfg["initial_phase"])
    state.limit[ids] = state.budgets[state.levels[ids]]
    state.hold[ids] = 0
    state.stats[ids] = 0.0
    state.arrived[ids] = state.captured[ids] = False
    state._reset_ids = ids
