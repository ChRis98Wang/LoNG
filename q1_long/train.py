"""Train the Q1 version of LoNG with its two-horizon recurrent PPO."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from q1_core import Camera, Q1Env
from q1_core.registry import DEFAULT_TASK, INPUT_VERSION, TASKS, task_spec

from .ppo import PPOConfig, update
from .runtime import CHECKPOINT, append_rows, load_checkpoint, make_model, make_spec, save_checkpoint, stack
from .sensors import SensorGrid
from .task import Curriculum, NavigationTask, default_max_steps, episode_seed, list_tasks, targets


class World:
    """Hold sensor and task histories for one world; reset only after terminal bootstrapping."""

    def __init__(self, env, spec, camera, use_risk, *, seed, worker, generation):
        self.env = env
        self.sensor = SensorGrid(camera, spec)
        self.use_risk = use_risk
        self.seed, self.worker, self.generation = seed, worker, generation
        self.episode = 0

    def reset(self, level):
        self.sensor.reset()
        self.layout_seed = episode_seed(
            self.seed, "train", self.env.task_id, level, self.episode,
            worker=self.worker, generation=self.generation,
        )
        self.raw, info = self.env.reset(level=level, seed=self.layout_seed)
        self.task = NavigationTask(self.env, info)
        self.episode += 1
        self.ticks = 0
        self._snapshot(info)

    def _snapshot(self, info):
        self.sensors = self.sensor.observe(self.raw)
        self.truth, self.hazard = targets(
            self.env, info, 1. - self.ticks / self.env.max_steps, self.use_risk,
        )

    def step(self, action):
        self.raw, reward, terminated, truncated, info = self.env.step(action)
        self.ticks += 1
        new_reward = self.task.advance(self.env, reward, info)
        self._snapshot(info)
        record = self.task.result(info, terminated, truncated) if terminated or truncated else None
        if record is not None:
            record.update(seed=self.layout_seed, seed_split="train", worker=self.worker)
        return new_reward, terminated, truncated, record


def _time_tensors(rows):
    return {key: torch.stack([t[key] for t in rows]) for key in rows[0]}


@torch.no_grad()
def collect(worlds, model, state, steps, curriculum=None, fixed_level=0):
    """Gather whole Q1 episodes/segments; bootstrap truncations on the final observation."""
    device = model.log_std.device
    initial = state
    snapshots, truths, hazards = [], [], []
    actions, logp, values, rewards, terms, truncs, means, saved_final = [], [], [], [], [], [], [], []
    completed = []
    for tick in range(steps):
        actor = stack([world.sensors for world in worlds], device)
        truth = stack([world.truth for world in worlds], device)
        snapshots.append(actor)
        truths.append(truth)
        if model.risk_field is not None:
            hazards.append(torch.as_tensor(np.stack([world.hazard for world in worlds]), device=device))
        out, _ = model(actor, truth, state)
        raw = out.dist.sample()
        actions.append(raw)
        means.append(out.mean)
        logp.append(out.dist.log_prob(raw))
        values.append(out.value)
        state = out.state
        observations = [world.step(vector) for world, vector in zip(worlds, raw.cpu().numpy())]
        reward, term, trunc, info = zip(*observations)
        rewards.append(torch.as_tensor(np.stack(reward), device=device))
        term = torch.as_tensor(term, dtype=torch.bool, device=device)
        trunc = torch.as_tensor(trunc, dtype=torch.bool, device=device)
        terms.append(term)
        truncs.append(trunc)
        ids = trunc.nonzero().flatten()
        if ids.numel():
            timeouts = [worlds[i] for i in ids.tolist()]
            final_actor = stack([world.sensors for world in timeouts], device)
            final_truth = stack([world.truth for world in timeouts], device)
            saved_final.append((tick, ids, model.values(final_actor, final_truth, state[:, ids])))
        for world, record in zip(worlds, info):
            if record is not None:
                completed.append(record)
                if curriculum is not None:
                    curriculum.report(record)
        ended = term | trunc
        if ended.any():
            state = state.masked_fill(ended[None, :, None], 0.)
            for i in ended.nonzero().flatten().tolist():
                worlds[i].reset(curriculum.level if curriculum is not None else fixed_level)

    last_actor = stack([world.sensors for world in worlds], device)
    last_truth = stack([world.truth for world in worlds], device)
    history_value = torch.stack(values)
    next_value = torch.cat((history_value[1:], model.values(last_actor, last_truth, state).unsqueeze(0)))
    for tick, ids, pre_reset in saved_final:
        next_value[tick, ids] = pre_reset
    batch = {
        "sensors": _time_tensors(snapshots), "truth": _time_tensors(truths),
        "hazard": torch.stack(hazards) if hazards else None, "initial_state": initial,
        "action": torch.stack(actions), "logp": torch.stack(logp), "value": history_value,
        "next_value": next_value, "reward": torch.stack(rewards),
        "terminated": torch.stack(terms), "truncated": torch.stack(truncs),
        "old_mean": torch.stack(means), "old_std": out.dist.stddev[0].clone(),
    }
    return batch, state, completed


def args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="verified external QYRO Q1 V3 XML")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--task", choices=tuple(TASKS["long"]))
    p.add_argument("--list-tasks", action="store_true", help="show task names and levels")
    p.add_argument("--level", help="fixed task difficulty or curriculum")
    p.add_argument("--seed", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--camera", type=Path, help="rectified Camera parameters as a JSON object")
    p.add_argument("--hidden", type=int)
    p.add_argument("--risk-weight", type=float, help="risk BCE weight, 0 disables the risk branch")
    p.add_argument("--initial-std", type=float)
    p.add_argument("--risk-scale", type=float, help="bounded risk conditioning, 0 runs prediction only")
    p.add_argument("--dr", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--num-envs", type=int, default=2)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=2)
    p.add_argument("--lr", type=float)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--smoke", action="store_true", help="require finite rollout and learned gradient checks")
    config = p.parse_args(argv)
    if not config.list_tasks and (config.model is None or config.out is None):
        p.error("--model and --out are required for training")
    return config


def main(argv=None):
    p = args(argv)
    if p.list_tasks:
        return list_tasks()
    if min(p.num_envs, p.steps, p.iterations, p.epochs, p.minibatches, p.threads) < 1:
        raise ValueError("counts must be positive")
    if p.lr is not None and (not np.isfinite(p.lr) or p.lr <= 0.):
        raise ValueError("learning rate must be finite and positive")
    torch.set_num_threads(p.threads)
    device = torch.device(p.device)
    if p.camera is not None and (p.width is not None or p.height is not None):
        raise ValueError("--camera supplies resolution as well as calibration; omit --width and --height")
    specified_camera = None
    if p.camera is not None:
        with p.camera.open(encoding="utf-8") as stream:
            specified_camera = Camera(**json.load(stream))
    task = p.task if p.task is not None else DEFAULT_TASK["long"]
    defaults = {
        "seed": 19, "hidden": 64, "risk_weight": .25, "risk_scale": .15, "initial_std": .36,
        "dr": True, "task": task, "level": "curriculum",
        "max_steps": default_max_steps(task),
    }
    path = p.out / "latest.pt"
    if path.exists() and (p.resume is None or path.resolve() != p.resume.resolve()):
        raise FileExistsError(f"existing checkpoint {path}; choose a new --out or --resume that checkpoint")
    external_spec = make_spec(p.model)
    if p.resume:
        data, model, spec, camera = load_checkpoint(p.resume, device, resume=True)
        if spec.dictionary() != external_spec.dictionary():
            raise ValueError("resume model geometry differs from the verified training geometry")
        if p.width not in (None, camera.width) or p.height not in (None, camera.height):
            raise ValueError("resume uses the checkpoint's rectified depth calibration")
        if specified_camera is not None and specified_camera != camera:
            raise ValueError("requested camera calibration differs from the checkpoint")
        settings = data["settings"].copy()
        for key in settings:
            argument = getattr(p, key)
            if argument is not None and argument != settings[key]:
                raise ValueError(f"resume uses saved {key}; start a new checkpoint to change it")
        start = data["iteration"]
        curriculum = Curriculum.restore(data["curriculum"])
        if curriculum.task != settings["task"]:
            raise ValueError("checkpoint task and curriculum disagree")
        torch.set_rng_state(data["torch_rng"])
    else:
        settings = {key: value if getattr(p, key) is None else getattr(p, key)
                    for key, value in defaults.items()}
        task_definition = task_spec("long", settings["task"])
        level = task_definition.levels[0] if settings["level"] == "curriculum" else int(settings["level"])
        curriculum = Curriculum(settings["task"], level)
        if settings["seed"] < 0 or settings["max_steps"] < 1:
            raise ValueError("seed must be nonnegative and max steps must be positive")
        spec = external_spec
        camera = specified_camera or Camera(width=288 if p.width is None else p.width,
                                            height=190 if p.height is None else p.height)
        torch.manual_seed(settings["seed"])
        model = make_model(spec, settings, device)
        start = 0
    model.train()
    ppo = PPOConfig(epochs=p.epochs, minibatches=p.minibatches, risk_field=settings["risk_weight"])
    optimizer = torch.optim.Adam(model.parameters(), lr=p.lr if p.lr is not None else 3e-4)
    if p.resume:
        optimizer.load_state_dict(data["optimizer"])
        if p.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = p.lr
    p.out.mkdir(parents=True, exist_ok=True)
    worlds = []
    for i in range(p.num_envs):
        env = Q1Env(
            p.model, task="long", task_id=settings["task"], level=curriculum.level, dr=settings["dr"],
            max_steps=settings["max_steps"], camera=camera,
        )
        world = World(
            env, spec, camera, ppo.risk_field > 0., seed=settings["seed"], worker=i, generation=start,
        )
        world.reset(curriculum.level)
        worlds.append(world)
    state = model.initial_state(p.num_envs)
    live_curriculum = curriculum if settings["level"] == "curriculum" else None
    for iteration in range(start + 1, start + p.iterations + 1):
        begin = time.perf_counter()
        batch, state, episodes = collect(
            worlds, model, state, p.steps, live_curriculum, curriculum.level,
        )
        split = time.perf_counter()
        metrics = update(model, optimizer, batch, ppo)
        after = time.perf_counter()
        metrics.update(
            iteration=iteration, level=curriculum.level, updates=iteration, transitions=p.steps * p.num_envs,
            task=settings["task"], seed=settings["seed"], seed_split="train",
            checkpoint_schema=CHECKPOINT, actor_input_version=INPUT_VERSION,
            collect_samples_per_s=p.steps * p.num_envs / (split - begin),
            update_samples_per_s=p.steps * p.num_envs / (after - split),
            episodes=len(episodes),
            successful=sum(row["success"] for row in episodes),
            settled=sum(row["settled"] for row in episodes),
            collisions=sum(row["collisions"] for row in episodes),
            mean_stability_reward=float(batch["reward"][..., 0].mean()),
            mean_navigation_reward=float(batch["reward"][..., 1].mean()),
            camera_cells=float(batch["sensors"]["grid"][..., 1, :, :].mean()),
            gamma=list(ppo.gamma), gae_lambda=list(ppo.lam),
        )
        if p.smoke:
            assert batch["action"].shape == (p.steps, p.num_envs, 22)
            assert batch["reward"].shape == (p.steps, p.num_envs, 2)
            assert all(torch.isfinite(batch[key]).all() for key in ("action", "value", "next_value", "reward"))
            assert metrics["optimizer_steps"] > 0 and np.isfinite(metrics["loss"])
            if ppo.risk_field > 0.:
                assert metrics["risk_grad_norm"] > 0. and np.isfinite(metrics["risk_grad_norm"])
        append_rows(p.out / "metrics.jsonl", [metrics])
        append_rows(p.out / "episodes.jsonl", [dict(iteration=iteration, **row) for row in episodes])
        save_checkpoint(path, model, spec, camera, settings, optimizer, curriculum, iteration)
        print(
            f"iteration={iteration} samples={metrics['transitions']} "
            f"loss={metrics['loss']:.5f} risk_grad={metrics['risk_grad_norm']:.5f} "
            f"episodes={len(episodes)} task={settings['task']} level={curriculum.level}"
        )
    return metrics


if __name__ == "__main__":
    main()
