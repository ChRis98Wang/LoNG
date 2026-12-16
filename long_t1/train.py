"""Recurrent, two-horizon PPO on the fixed-camera T1 course."""
import argparse
from pathlib import Path
import time

import torch

from .env import T1Env
from .ppo import PPOConfig, update
from .run import (add_phase_args, load_config, make_model, on_device,
                  phase_overrides, save, setup, write_json)
from .task import Curriculum
from .terrain import SCENES


@torch.no_grad()
def collect(env, model, state, obs, steps, device):
    """One T×B rollout. Reuse subsequent predictions except at truncations or T."""
    state0 = state
    observations = []
    actions, logps, values, rewards, terminal, timeout = [], [], [], [], [], []
    finals, records = [], []
    for tick in range(steps):
        observations.append(obs)
        out = model(obs, state)
        sample = out.dist.sample()
        actions.append(sample)
        logps.append(out.dist.log_prob(sample))
        values.append(out.value)
        next_obs, reward, term, trunc, info = env.step(sample)
        records.extend(info)
        rewards.append(reward)
        terminal.append(term)
        timeout.append(trunc)
        state = out.state
        done = term | trunc
        if trunc.any():
            # Snapshot *before* resetting both the environment and recurrent state.
            idx = trunc.nonzero().flatten()
            final = on_device({k: v[idx] for k, v in next_obs.items()}, device)
            ids = idx.to(device)
            finals.append((tick, ids, model.values(final, state[:, ids])))
        if done.any():
            state = state.masked_fill(done.to(device)[None, :, None], 0)
            next_obs = env.reset(done.numpy())
        obs = on_device(next_obs, device)
    value = torch.stack(values)
    future = torch.cat((value[1:], model.values(obs, state).unsqueeze(0)))
    for tick, ids, v in finals:
        future[tick, ids] = v
    batch = {k: torch.stack([o[k] for o in observations]) for k in obs}
    args = (batch, state0, torch.stack(actions), torch.stack(logps), value,
            torch.stack(rewards).to(device), future, torch.stack(terminal).to(device),
            torch.stack(timeout).to(device))
    return args, state, obs, records


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="default configs/t1.toml, or checkpoint on resume")
    p.add_argument("--out", type=Path, default=Path("runs/t1"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--scene", choices=["curriculum", *SCENES])
    p.add_argument("--device")
    for arg in ("num-envs", "steps", "iterations", "hidden", "workers", "threads", "epochs",
                "minibatches", "save-every", "seed"):
        p.add_argument("--" + arg, type=int)
    p.add_argument("--lr", type=float)
    add_phase_args(p)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    args = vars(a)
    out = a.out
    latest = out / "latest.pt"
    if latest.exists() and (not a.resume or latest.resolve() != a.resume.resolve()):
        raise FileExistsError(f"{latest} exists. Use --resume {latest} or a fresh --out.")
    ckpt = torch.load(a.resume, map_location="cpu", weights_only=True) if a.resume else None
    if ckpt and a.config:
        raise ValueError("resume reads settings from checkpoint; use CLI overrides")
    cfg = ckpt["config"] if ckpt else load_config(a.config or "configs/t1.toml")
    train = cfg["train"]
    for key in train:
        if args.get(key) is not None:
            train[key] = args[key]
    phase_overrides(cfg, args)
    if a.scene:
        cfg["task"]["scene"] = a.scene
    if min(train[k] for k in ("num_envs", "steps", "iterations", "save_every",
                               "epochs", "minibatches", "lr")) <= 0 or train["workers"] < 0:
        raise ValueError("expected positive training parameters and nonnegative workers")
    start = ckpt["iteration"] if ckpt else 0
    n, steps, device = train["num_envs"], train["steps"], train["device"]
    seed = train["seed"] + start
    setup(device, train["threads"], seed)
    ppo = PPOConfig(epochs=train["epochs"], minibatches=train["minibatches"], **cfg["ppo"])
    model = make_model(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train["lr"])
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = train["lr"]
    env = T1Env(cfg, n, seed, workers=train["workers"])
    if ckpt:
        env.curriculum = Curriculum(**ckpt["curriculum"])
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / f"settings_{start:07d}.json", cfg)
    print(f"device={device} physics=MuJoCo-CPU n={n} H={steps} hidden={model.hidden} "
          f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    try:
        obs = on_device(env.reset(), device)
        state = model.initial_state(n)
        end = start + train["iterations"]
        for it in range(start + 1, end + 1):
            t0 = time.perf_counter()
            batch, state, obs, records = collect(env, model, state, obs, steps, device)
            t1 = time.perf_counter()
            metrics = update(model, optimizer, *batch, cfg=ppo)
            t2 = time.perf_counter()
            metrics.update(iteration=it, samples=n*steps, episodes=len(records),
                           level=env.curriculum.level, collect_s=round(t1-t0, 4),
                           update_s=round(t2-t1, 4), samples_per_s=round(n*steps/(t2-t0), 1),
                           reward_stab=batch[5][..., 0].mean().item(),
                           reward_nav=batch[5][..., 1].mean().item(),
                           visible_fraction=batch[0]["grid"][:, :, 1].mean().item())
            if torch.device(device).type == "cuda":
                metrics["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20)
            if records:
                for reason in ("success", "failure", "timeout"):
                    metrics[reason + "_rate"] = sum(r["reason"] == reason for r in records)/len(records)
                for key in ("slip_m_s", "phase_mae", "distance_m", "peak_sampled_n"):
                    metrics[key] = sum(r[key] for r in records)/len(records)
                for record in records:
                    write_json(out / "episodes.jsonl", dict(iteration=it, **record), append=True)
            print(write_json(out / "metrics.jsonl", metrics, append=True), flush=True)
            if it % train["save_every"] == 0 or it == end:
                save(latest, cfg, it, model, optimizer, env.curriculum)
            del batch
    finally:
        env.close()


if __name__ == "__main__":
    main()
