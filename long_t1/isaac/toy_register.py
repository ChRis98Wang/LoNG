"""Gymnasium registration & Newton MJWarp launcher for LoNG-Toy-T1-v0."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from typing import Any

TOY_TASK_ID = "LoNG-Toy-T1-v0"

if find_spec("gymnasium") is not None:
    import gymnasium as gym

    if TOY_TASK_ID not in gym.registry:
        gym.register(
            id=TOY_TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__.rsplit('.', 1)[0]}.toy_env_cfg:T1ToyEnvCfg"},
        )


def make_toy_env_cfg(settings: dict[str, Any], seed: int) -> Any:
    import isaaclab.sim as sim_utils

    from .toy_env_cfg import T1ToyEnvCfg, T1ToySceneCfg

    train = settings.get("train", {})
    toy = settings.get("toy", settings)
    device = str(train.get("device", "cuda:0"))
    num_envs = int(train.get("num_envs", 128))
    scene_name = str(toy.get("scene", {}).get("name", "curriculum"))
    layout_seed = int(toy.get("scene", {}).get("layout_seed", seed))
    grid_cfg = toy.get("grid", {})
    dec_cfg = toy.get("decoder", {})

    return T1ToyEnvCfg(
        settings=settings,
        seed=int(seed),
        sim=sim_utils.SimulationCfg(device=device),
        scene=T1ToySceneCfg(num_envs=num_envs, env_spacing=200.0),
        scene_name=scene_name,
        layout_seed=layout_seed,
        toy_start_level=int(toy.get("curriculum", {}).get("start_level", 0)),
        progressive_dr=bool(toy.get("domain_randomization", {}).get("progressive_dr", True)),
        terminate_on_toy_contact=bool(toy.get("reward", {}).get("terminate_on_toy_contact", False)),
        route_guard_enabled=bool(toy.get("reward", {}).get("route_guard_enabled", True)),
        grid_resolution_m=float(grid_cfg.get("resolution_m", 0.05)),
        grid_x_bounds_m=tuple(float(v) for v in grid_cfg.get("x_bounds_m", (-0.40, 1.60))),
        grid_y_bounds_m=tuple(float(v) for v in grid_cfg.get("y_bounds_m", (-0.75, 0.75))),
        decoder_edge_threshold_m=float(dec_cfg.get("edge_threshold_m", 0.015)),
        decoder_hazard_threshold_m=float(dec_cfg.get("hazard_threshold_m", 0.030)),
    )


@contextmanager
def launch_toy(settings: dict[str, Any], seed: int, *, native_play=None) -> Iterator[Any]:
    import gymnasium as gym
    from isaaclab.app import launch_simulation

    cfg = make_toy_env_cfg(settings, seed)
    if settings.get("isaac", {}).get("evaluation_dr") == "clean":
        cfg.observations.policy.enable_corruption = False
    launcher_args = {"device": cfg.sim.device, "device_explicit": True}
    visuals = nullcontext()
    if native_play is not None:
        from .play_native import native_scene

        visuals = native_scene(cfg, native_play)
        launcher_args["visualizer"] = "newton"
    elif settings.get("isaac", {}).get("play_single_window"):
        launcher_args["visualizer"] = "none"
    with visuals, launch_simulation(cfg=cfg, launcher_args=launcher_args):
        env = gym.make(TOY_TASK_ID, cfg=cfg)
        try:
            yield env.unwrapped
        finally:
            env.close()
