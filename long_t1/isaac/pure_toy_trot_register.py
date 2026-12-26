"""Gymnasium registration & launcher for LoNG-Pure-Toy-Trot-T1-v0."""

from __future__ import annotations

from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any, Iterator

PURE_TOY_TROT_TASK_ID = "LoNG-Pure-Toy-Trot-T1-v0"

if find_spec("gymnasium") is not None:
    import gymnasium as gym

    if PURE_TOY_TROT_TASK_ID not in gym.registry:
        gym.register(
            id=PURE_TOY_TROT_TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__.rsplit('.', 1)[0]}.t1_env_cfg:T1EnvCfg"},
        )


@contextmanager
def launch_pure_toy_trot(settings: dict[str, Any], seed: int) -> Iterator[Any]:
    """Launch pure LoNG 7-terrain + Toy special foothold + universal Trot environment."""
    from .launcher import launch

    with launch(settings, seed, task_id=PURE_TOY_TROT_TASK_ID) as env:
        yield env
