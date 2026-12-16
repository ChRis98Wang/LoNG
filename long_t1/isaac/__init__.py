"""QYRO T1 task registration. Tensor utilities also work without Isaac Lab."""

from importlib.util import find_spec

TASK_ID = "LoNG-Navigation-T1-v0"

if find_spec("gymnasium") is not None:
    import gymnasium as gym

    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.t1_env_cfg:T1EnvCfg"},
    )
