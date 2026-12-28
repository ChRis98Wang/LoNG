"""Phase-conditioned joint targets. Wheels retain the USD passive damping."""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from ..precision_control import filter_residual, parking_control, placement_zone
from ..task import lift_bias
from .state import task_state


class T1JointPositionAction(ActionTerm):
    """Apply 12 named leg commands with optional 200 Hz interpolation."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.state = state = task_state(env)
        self._command = self._asset.data.default_joint_pos.torch.clone()
        self._target = self._command[:, state.legs].clone()
        self._raw = torch.zeros_like(self._target)
        self._interpolate = cfg.interpolate
        if self._interpolate and (env.sim.backend_manager.handles_decimation() or env.cfg.decimation % 4):
            raise ValueError("200 Hz interpolation requires four target updates per control step")
        self._scale = state.home.new_tensor(cfg.action_scale).repeat(4)
        if self._scale.shape != (12,) or not (self._scale > 0).all() or not 0 <= cfg.lift_bias_m <= 0.12:
            raise ValueError("invalid joint scales or lift height")

    @property
    def action_dim(self):
        return 12

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._target

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0.0
        self.state._odo_action[ids] = 0.0
        self.state.park_best[ids] = float("inf")
        self._command[ids] = self._asset.data.default_joint_pos.torch[ids]
        self._target[ids] = self.state.home
        self.state._actions[ids] = self.state.prev[ids] = self.state.older[ids] = 0.0

    def process_actions(self, actions):
        self._env.extras.pop("final_obs", None)
        self._env.extras["episodes"] = []
        self._env.extras["reward_channels"] = actions.new_zeros(self.num_envs, 2)
        state = self.state
        self._raw = actions.clone()
        state._odo_action = self._raw.detach()
        state.older, state.prev, state._actions = state.prev, state._actions, actions.detach().clamp(-1, 1)
        goal = state.observation("goal")
        if state.precision_stage:
            # The same pre-action sensor estimate drives the actor's lock gate,
            # the clock preview and the clock update at the end of this tick.
            state.parked, state.clock_target = parking_control(
                goal, state.parked, state.task["pos_tol_m"], state.task["yaw_tol_rad"],
                control=getattr(state, "park_control", None),
            )
            state.moving = ~state.parked
            state.step_zone = placement_zone(goal) & (state.precision_stage != "park")
            preview = state.clock.preview(state.clock_target)
            state._actions = filter_residual(state.prev, state._actions, preview.activity)
        else:
            state.moving = (goal[:, 2].expm1() > state.task["pos_tol_m"]) | (
                torch.atan2(goal[:, 4], goal[:, 3]).abs() > state.task["yaw_tol_rad"]
            )
        command = state.home + state._actions * self._scale
        if self.cfg.lift_bias_m:
            if not state.precision_stage:
                preview = state.clock.preview(state.moving)
            command += lift_bias(preview.swing, self.cfg.lift_bias_m)
        if state.dr is not None:
            if self._env.common_step_counter % 5 == 0:
                state.dr.disturb(state.episode_length_buf * self._env.step_dt)
            command = (
                torch.lerp(command, state.home + state.prev * self._scale, state.dr.lag.clamp(0, 1))
                + state.dr.bias
            )
        self._start = self._target
        self._target = command.clamp(state.lo, state.hi)
        if state.placement_trace is not None:
            state.placement_trace.command(self._asset.data.root_link_pose_w.torch, state.origin, self._target)
        self._substep = 0

    def apply_actions(self):
        fraction = (self._substep // (self._env.cfg.decimation // 4) + 1) * 0.25 if self._interpolate else 1.0
        self._command[:, self.state.legs] = torch.lerp(self._start, self._target, fraction)
        self._asset.actuators.target_command.set_position_index(value=self._command)
        self._substep += 1


@configclass
class T1JointPositionActionCfg(ActionTermCfg):
    class_type: type = T1JointPositionAction
    asset_name: str = "robot"
    interpolate: bool = True
    action_scale: tuple[float, float, float] = (0.20, 0.28, 0.32)
    lift_bias_m: float = 0.0
