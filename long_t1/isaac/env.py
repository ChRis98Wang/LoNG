"""Adapter between Isaac Lab's same-step reset and LoNG's two learned returns."""

import torch


def rotate(q, vec, inverse=False):
    """Apply Isaac Lab 3's xyzw quaternion to one vector per link."""
    xyz = -q[..., :3] if inverse else q[..., :3]
    t = 2 * torch.linalg.cross(xyz, vec)
    return vec + q[..., 3:] * t + torch.linalg.cross(xyz, t)


def _merge(obs):
    return {**obs["policy"], **obs["critic"]}


class PPOAdapter:
    """Expose the two reward channels and the pre-reset observation to the collector."""

    autoreset = True

    def __init__(self, env):
        self.env = env
        self.placement_trace = None
        settings = getattr(getattr(env, "cfg", None), "settings", {})
        if "placement" in settings or "pff" in settings:
            self.placement_trace = env.command_manager.get_term("goal").state.placement_trace
        self.final_obs = None

    @property
    def curriculum(self):
        return self.env.command_manager.get_term("goal").state.curriculum

    @curriculum.setter
    def curriculum(self, value):
        self.env.command_manager.get_term("goal").state.curriculum = value

    def reset(self):
        obs, _ = self.env.reset()
        self.final_obs = None
        return _merge(obs)

    def step(self, action):
        obs, _, term, trunc, extras = self.env.step(action)
        self.final_obs = _merge(extras["final_obs"]) if "final_obs" in extras else None
        # Isaac Lab reuses flag buffers on the next step. Rollouts need snapshots.
        return _merge(obs), extras["reward_channels"], term.clone(), trunc.clone(), extras["episodes"]
