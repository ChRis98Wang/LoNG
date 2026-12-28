"""T1 episode placement and actuator state reset, run by EventManager."""

import torch

from .state import indices, task_state


def reset_robot(env, env_ids):
    state = task_state(env)
    ids = indices(env, env_ids)
    robot = env.scene["robot"]
    mixed = getattr(state, "mixed", False)
    if mixed:
        level = state.reset_levels(ids)
    elif state.scene_name == "curriculum":
        level = state.curriculum.level
    else:
        level = state.scenes.index(state.scene_name)
    state.levels[ids] = level

    data = robot.data
    if not state.auto_reset and len(ids) == env.num_envs:
        state._obs = None
        state.camera.restart()
        # The base reset(seed=...) seeds the CPU generator. Drawing from its
        # stream keeps unseeded resets distinct and explicit seeds reproducible.
        seed = torch.randint(0, 2**31 - 1, (), device="cpu").item()
        state.rng.manual_seed(seed)
        state.camera.rng.manual_seed(seed + 1)
        if getattr(state, "step_requests", None) is not None:
            state.step_requests.rng.manual_seed(seed + 19001)

    if getattr(state, "layouts", None) is not None:
        if not state.auto_reset and len(ids) == env.num_envs:
            state.layouts.variants.fill_(-1)
        state.layouts.place(ids, level, state.rng, state.origin, env.scene.env_origins,
                            state.offsets, state.boxes, state._courses)
    else:
        state.origin[ids] = env.scene.env_origins[ids] + state.offsets[level]
        state.boxes = state._courses[state.levels]
        if state.scene_name == "flat":
            state.boxes = state.boxes[:, :0]
    q = data.default_joint_pos.torch[ids].clone()
    v = data.default_joint_vel.torch[ids].clone()
    if state.experimental:
        state.odom.reset(ids)
        state.signals.reset(ids)
        if state.toy_audit is not None:
            state.toy_audit.reset(ids)
        if getattr(state, "placement", None) is not None:
            state.placement.reset(ids)
            if state.placement_trace is not None:
                state.placement_trace.reset(ids)
        physical, heavy = state.dr_probabilities(level) if mixed else state.dr_probabilities()
        if state.dr is not None:
            state.dr.reset(ids, q, v, physical)
        state.camera.reset(ids, heavy)
    else:
        state.camera.reset(ids)
    pose = data.default_root_pose.torch[ids].clone()
    pose[:, :3] += state.origin[ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=v, env_ids=ids)
    if state.auto_reset:
        # ManagerBasedEnv.reset handles explicit resets. Auto reset needs
        # fresh forward kinematics for the very first foot observations.
        env.sim.forward()
    state.clock.reset(ids, phase=state.robot_cfg["initial_phase"])
    if getattr(state, "precision_stage", None):
        state.parked[ids] = False
        if state.step_requests is not None:
            state.step_requests.reset(ids)
    state.limit[ids] = state.budgets[state.levels[ids]]
    if getattr(state, "park_course", None) is not None:
        state.park_course.reset(state, ids)
    state.hold[ids] = 0
    state.stats[ids] = 0.0
    state.arrived[ids] = state.captured[ids] = False
    state._reset_ids = ids
