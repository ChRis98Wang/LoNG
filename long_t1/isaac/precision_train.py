"""Train the T1 stone course using LoNG recurrent horizon-split PPO."""

import gymnasium as gym
from .launcher import launch
from .pure_toy_trot_train import main as run


TASK_ID = "LoNG-Precision-T1-v0"
if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": "long_t1.isaac.t1_env_cfg:T1EnvCfg"},
    )


def launch_precision(settings, seed):
    return launch(settings, seed, task_id=TASK_ID)


def main(argv=None):
    run(argv, precision=True)


if __name__ == "__main__":
    main()
