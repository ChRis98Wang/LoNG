"""Use the same registered Isaac Lab environment for training and evaluation."""

from contextlib import contextmanager

from . import TASK_ID


@contextmanager
def launch(settings, seed, task_id=TASK_ID):
    import gymnasium as gym
    from isaaclab.app import launch_simulation

    from .t1_env_cfg import make_env_cfg

    cfg = make_env_cfg(settings, seed)
    with launch_simulation(cfg=cfg, launcher_args={"device": cfg.sim.device, "device_explicit": True}):
        env = gym.make(task_id, cfg=cfg)
        try:
            yield env.unwrapped
        finally:
            env.close()
