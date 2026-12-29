"""Recurrent, two-horizon PPO on the fixed-camera T1 course."""
import argparse
import time
from contextlib import closing
from pathlib import Path

import torch

from . import parallel
from .experiment import record_run
from .isaac.staged import tune_lr
from .ppo import PPOConfig, update
from .rollout_timing import profile_rollout, section
from .run import (
    add_phase_args,
    append_episodes,
    load_config,
    make_model,
    on_device,
    phase_overrides,
    save,
    setup,
    upgrade_tof,
    write_json,
)
from .task import Curriculum
from .terrain import SCENES


@torch.no_grad()
def collect(env, model, state, obs, steps, device, *, policy_snapshot=None, scene_levels=None):
    """One T×B rollout. Reuse subsequent predictions except at truncations or T."""
    means, routes, locks = [], [], []
    conditions, lead_logits, leg_peaks = [], [], []
    state0 = state
    autoreset = getattr(env, "autoreset", False)
    batch = {key: v.new_empty((steps,*v.shape)) for key,v in obs.items()}
    if scene_levels is not None:
        from .isaac.mixed import WALK
        batch["_toy_mask"] = torch.empty(steps, scene_levels.numel(), device=device, dtype=torch.bool)
    actions, logps, values, rewards, terminal, timeout = [], [], [], [], [], []
    finals, records = [], []
    trace = getattr(env, "placement_trace", None)
    empirical = getattr(getattr(model, "placement", None), "event", None) is not None
    if empirical and not getattr(trace, "record_outcomes", False):
        raise RuntimeError("Field training requires post-action leg contact events")
    events, predictions = [], []
    for tick in range(steps):
        for key,v in obs.items():
            batch[key][tick].copy_(v)
        if scene_levels is not None:
            # Capture the label's lane BEFORE Isaac's same-step reset.
            torch.lt(scene_levels, WALK, out=batch["_toy_mask"][tick])
        with section("policy"):
            out = model(obs, state) if trace is None else model(obs, state, placement_trace=trace)
            if policy_snapshot is not None:
                means.append(out.mean)
            if getattr(model, "_pff_routes", None) is not None:
                routes.append(model._pff_routes)
            if getattr(model, "_lock_route", None) is not None:
                locks.append(model._lock_route)
            if getattr(model, "_actor_condition", None) is not None:
                conditions.append(model._actor_condition[0])
            if getattr(model, "_lead_logits", None) is not None:
                lead_logits.append(model._lead_logits[0])
            sample = out.dist.sample()
            actions.append(sample)
            logps.append(out.dist.log_prob(sample))
            values.append(out.value)
        with section("env"):
            next_obs, reward, term, trunc, info = env.step(sample)
        if empirical:
            if lead_logits:
                leg_peaks.append(trace.leg_peak_n)
            events.append(trace.leg_events)
            predictions.append(model.placement.collection_logits.gather(
                -1, locks[-1][..., 1:2].long()).squeeze(-1))
        records.extend(info)
        rewards.append(reward)
        terminal.append(term)
        timeout.append(trunc)
        state = out.state
        if info:
            with section("reset"):
                # Manager episode IDs are already on the host. Avoid nonzero()
                # synchronizations and one tiny critic forward per truncation tick.
                # Both success and timeout use time_out=True in T1ToyEnvCfg.
                ended = [r for r in info if r["reason"] != "failure"]
                if ended:
                    if autoreset and all("env" in row for row in ended):
                        idx = torch.tensor([row["env"] for row in ended], dtype=torch.long).to(
                            trunc.device, non_blocking=True
                        )
                    else:
                        idx = trunc.nonzero().flatten()
                    terminal_obs = env.final_obs if autoreset else next_obs
                    ids = idx.to(device)
                    # Only the two critics are bootstrapped. Neither the PFF banks
                    # nor the lock state are consumed by model.values().
                    snapshot = {k: v.index_select(0, idx).to(device) for k, v in terminal_obs.items()
                                if k not in ("pff_labels", "pff_valid", "placement_labels",
                                             "hazard", "foothold_map", "odom_pose", "estimated_step")}
                    finals.append((tick, ids, snapshot, state[:8].index_select(1, ids)))
                done = term | trunc
                state = state.masked_fill(done.to(device)[None, :, None], 0)
                if not autoreset:
                    next_obs = env.reset(done)
        obs = on_device(next_obs, device)
    if policy_snapshot is not None:
        # LoNG uses one state-independent 12-vector of standard deviations per rollout.
        policy_snapshot.update(old_mean=torch.stack(means), old_std=out.dist.stddev[0].clone())
    if routes:
        batch["pff_routes"] = torch.stack(routes)
    if locks:
        batch["lock_route"] = torch.stack(locks)
    if conditions:
        batch["foot_condition"] = torch.stack(conditions)
    if lead_logits:
        from .k_lead import lead_targets

        ended = torch.stack(terminal) | torch.stack(timeout)
        batch["_k_targets"] = lead_targets(torch.stack(leg_peaks), ended, batch["_toy_mask"])
        batch["_k_logits"] = torch.stack(lead_logits)
    if empirical:
        from .isaac.leg_outcomes import label_outcomes
        active = state0[-1, :, :20].reshape(-1, 4, 5)[..., 0] > 0
        targets = label_outcomes(batch["lock_route"], active, torch.stack(events),
                                 torch.stack(terminal) | torch.stack(timeout))
        if "_toy_mask" in batch:
            targets.masked_fill_(~batch["_toy_mask"][..., None], -1)
        batch["_leg_targets"] = targets
        batch["_leg_logits"] = torch.stack(predictions)
    value = torch.stack(values)
    with section("bootstrap"):
        future = torch.cat((value[1:], model.values(obs, state).unsqueeze(0)))
        if finals:
            terminal_batch = {k: torch.cat([f[2][k] for f in finals]) for k in finals[0][2]}
            final_values = model.values(terminal_batch, torch.cat([f[3] for f in finals], dim=1))
            for (tick, ids, _, _), v in zip(finals, final_values.split([f[1].numel() for f in finals]), strict=True):
                future[tick, ids] = v
    args = (batch, state0, torch.stack(actions), torch.stack(logps), value,
            torch.stack(rewards).to(device), future, torch.stack(terminal).to(device),
            torch.stack(timeout).to(device))
    return args, state, obs, records


def parse(argv=None, *, isaac=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="default configs/t1.toml, or checkpoint on resume")
    p.add_argument("--out", type=Path, default=Path("runs/lab" if isaac else "runs/t1"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--scene", choices=["curriculum", *SCENES])
    p.add_argument("--device")
    for arg in ("num-envs", "steps", "iterations", "hidden", "workers", "threads", "epochs",
                "minibatches", "save-every", "seed"):
        p.add_argument("--" + arg, type=int)
    p.add_argument("--lr", type=float)
    if isaac:
        p.add_argument("--physics", choices=("newton_mjwarp", "isaacsim_physx"))
        p.add_argument("--physics-hz", type=int, choices=(200, 400, 500, 1000),
                       help="500 holds a 50 Hz target. Other rates interpolate targets at 200 Hz.")
        p.add_argument("--layout-seed", type=int)
        p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=None)
    add_phase_args(p)
    return p.parse_args(argv)


def main(argv=None, *, isaac=False):
    a = parse(argv, isaac=isaac)
    args = vars(a)
    out = a.out
    latest = out / "latest.pt"
    if latest.exists() and (not a.resume or latest.resolve() != a.resume.resolve()):
        raise FileExistsError(f"{latest} exists. Use --resume {latest} or a fresh --out.")
    ckpt = torch.load(a.resume, map_location="cpu", weights_only=True) if a.resume else None
    if ckpt and ckpt["config"].get("precision_stage"):
        raise ValueError("V20 uses precision_train with a passed source stage")
    if ckpt and a.config:
        raise ValueError("resume reads settings from checkpoint; use CLI overrides")
    cfg = ckpt["config"] if ckpt else load_config(a.config)
    train = cfg["train"]
    backend = "isaaclab" if isaac else "mujoco"
    if ckpt and cfg.get("backend", "mujoco") != backend:
        raise ValueError("Use the original training backend for --resume.")
    if ckpt:
        upgrade_tof(cfg)
    elif a.config:
        # Keep an intentionally selected 72x42 raster on subsequent loads.
        cfg["explicit_tof_resolution"] = True
    cfg["backend"] = backend
    if isaac:
        if not ckpt and not a.config:
            train.update(num_envs=128, device="cuda:0", minibatches=8)
        if "isaac" not in cfg or cfg["isaac"]["camera_name"] != "tof_main":
            raise ValueError("Isaac Lab requires the single head-mounted tof_main configuration")
        for k in ("physics", "physics_hz", "warmup", "layout_seed"):
            if args.get(k) is not None:
                cfg["isaac"][k] = args[k]
        if a.workers:
            raise ValueError("Isaac Lab uses one batched scene, omit --workers")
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
    n, device = train["num_envs"], train["device"]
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
    if isaac:
        from .isaac.env import PPOAdapter
        from .isaac.launcher import launch

        with launch(cfg, seed) as raw:
            env = PPOAdapter(raw)
            run(env, cfg, model, optimizer, ppo, out, start, ckpt)
    else:
        from .env import T1Env
        with closing(T1Env(cfg, n, seed, workers=train["workers"])) as env:
            run(env, cfg, model, optimizer, ppo, out, start, ckpt)


def run(env, cfg, model, optimizer, ppo, out, start, ckpt, *, initial_odom=None):
    train = cfg["train"]
    n, steps, device = train["num_envs"], train["steps"], train["device"]
    root = parallel.rank() == 0
    world = parallel.world_size()
    total_n = n * world
    if world > 1 and not cfg.get("precision_stage"):
        raise ValueError("Use precision_train for distributed training")
    latest = out / "latest.pt"
    physics = "MuJoCo-CPU"
    if cfg["backend"] == "isaaclab":
        physics = "IsaacLab/" + cfg["isaac"]["physics"]
    camera = cfg["camera"]
    if ckpt:
        saved = ckpt["curriculum"]
        if "toy" in cfg:
            from dataclasses import asdict
            if set(saved)!=set(asdict(env.curriculum)):
                raise ValueError("Incompatible toy curriculum. Restart with the sensor-only task.")
            # A fixed scene owns its DR tier. Discard partial windows from
            # checkpoints that used entry into the goal circle for promotion.
            if cfg["toy"]["scene"]["name"] == "curriculum":
                if cfg.get("toy_outcome_schema") == "settled-v1":
                    for key, value in saved.items():
                        setattr(env.curriculum, key, value)
                else:
                    env.curriculum.level = saved["level"]
            env.env.command_manager.get_term("goal").state.camera.total_steps = cfg.get("camera_ticks",start*steps)
        else:
            env.curriculum = Curriculum(**saved)
    readiness = None
    park_course = None
    park_fmn = None
    if cfg.get("precision_stage"):
        from .isaac.precision_course import Readiness

        readiness = Readiness(cfg["precision_stage"], cfg["precision_smoke"])
        if ckpt or start or (initial_odom is None) != (readiness.stage == "park"):
            raise ValueError("A Precision stage begins with a fresh optimizer and its own GRU source")
    supervisor = None
    odom_saved = ckpt.get("gru_odom") if ckpt else None
    if "gru_odom" in cfg or odom_saved is not None:
        from .odom_runtime import FMN_SCHEMA, attach_odom
        from .odom_supervision import OdomSupervisor

        task = env.env.command_manager.get_term("goal").state
        source = ckpt if initial_odom is None else {"config": cfg, "gru_odom": initial_odom}
        schema = cfg.get("gru_odom", {}).get("schema")
        runtime = attach_odom(task.odom, source, create=source is None, schema=schema)
        if parallel.active():
            parallel.sync_module(runtime.model)
        if readiness is not None:
            task.camera.total_steps = cfg.get("camera_ticks", 0)
            if readiness.stage == "park":
                from .isaac.park_course import ParkCourse

                task.park_course = park_course = ParkCourse(
                    task.levels, brake_drill=cfg.get("park_practice", {}).get("brake_drill", False)
                )
                if cfg.get("park_fmn"):
                    from .isaac.park_fmn import ParkFMN

                    park_fmn = ParkFMN(cfg["park_fmn"])
        if cfg["gru_odom"].get("joint"):
            if schema == FMN_SCHEMA:
                from .fmn_supervision import FmnSupervisor

                supervisor = FmnSupervisor(
                    runtime, initial_odom or odom_saved, smoke=cfg["precision_smoke"]
                )
            else:
                supervisor = OdomSupervisor(runtime, odom_saved)
            # At gain zero the policy needs only analytic increments. Let the
            # supervisor run the GRU once per sequence instead of twice.
            runtime.defer_shadow = runtime.gain == 0
            task.odom_supervisor = supervisor
    mixed = cfg.get("toy", {}).get("curriculum", {}).get("profile") == "mixed14"
    scene_levels = None
    if mixed:
        from .isaac.mixed import mixed_metrics, verify_initial_mix
        from .isaac.mixed_odom import Handover
        if supervisor is None or not task.mixed:
            raise ValueError("Mixed training requires joint odometry and the mixed Manager task")
        if parallel.active():
            task.defer_curriculum = True
        scene_levels = task.levels
        env.curriculum.mix_iteration = start + 1
        if readiness is None:
            gate = Handover.restore(cfg)
            gate.bind(runtime)
        elif schema != FMN_SCHEMA:
            # V20 eligibility was established in place. Do not implicitly
            # change gain on episode boundaries via the legacy toy controller.
            runtime.episode_gain = runtime.hidden.new_full((n,), runtime.gain)
    if "toy" in cfg:
        cfg["toy_outcome_schema"] = "settled-v1"
    experiment = None
    if root:
        out.mkdir(exist_ok=True, parents=True)
        experiment = record_run(
            out, cfg, start, train["iterations"], baseline="risk",
            curriculum=env.curriculum, resume=ckpt is not None,
        )
        if experiment:
            print(f"experiment={experiment['experiment_id']} method={experiment['method']} "
                  f"stage={experiment['stage']} revision={experiment['git']['commit']}", flush=True)
        write_json(out / f"settings_{start:07d}.json", cfg)
    print(f"device={device} physics={physics} camera=tof_main "
          f"rank={parallel.rank()}/{world} global_n={total_n} resolution={camera['width']}x{camera['height']} n={n} H={steps} hidden={model.hidden} "
          f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    obs = on_device(env.reset(), device)
    if mixed:
        occupied = verify_initial_mix(task)
        print(f"mixed14 first reset: {occupied}/{n} toy environments, "
              f"{env.curriculum.toy_count} toys each, next iteration {start+1}", flush=True)
    state = model.initial_state(n)
    end = start + train["iterations"]
    previous_start = None
    for it in range(start + 1, end + 1):
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        if park_fmn is not None:
            reset_obs = park_fmn.activate(park_course, supervisor, cfg, env)
            if reset_obs is not None:
                obs = on_device(reset_obs, device)
                state = model.initial_state(n)
            switched = reset_obs is not None
            del reset_obs
        if mixed:
            env.curriculum.mix_iteration = it
        if readiness is not None and readiness.stage == "field" and cfg.get("field_ramp"):
            gain = min(1.0, (it - 1) / max(1, cfg["field_ramp"] - 1))
            cfg["field_gain"] = model.placement.field_gain = gain
        policy_snapshot = {}
        if supervisor is not None:
            supervisor.begin()
        with profile_rollout(it, device) as timings:
            batch, state, obs, records = collect(
                env, model, state, obs, steps, device, policy_snapshot=policy_snapshot, scene_levels=scene_levels
            )
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        if world > 1:
            torch.distributed.barrier()
        t1 = time.perf_counter()
        # Do not train the field to predict constant "safe" on empty courses.
        # Empty stages only advance, so ending a rollout in one implies all
        # its sampled lanes are empty. PFF also masks rows during transitions.
        if getattr(env.curriculum, "stage_name", None) in ("walk", "brake", "full"):
            policy_snapshot["geometry_weight"] = 0.0
        if cfg.get("clock_ik"):
            from .ik_guidance import prepare, weight_at

            weight = weight_at(cfg["clock_ik"], it, park_course.phase)
            cfg["clock_ik_weight"] = weight
            if weight > 0:
                policy_snapshot["clock_ik"] = prepare(model, batch[0], weight)
        metrics = update(model, optimizer, *batch, cfg=ppo, **policy_snapshot)
        if cfg.get("clock_ik"):
            policy_snapshot.pop("clock_ik", None)
            metrics.update(clock_ik_weight=weight, clock_ik_off=int(weight == 0),
                           clock_ik_end=cfg["clock_ik"]["end"])
        if supervisor is not None:
            # Graph is disjoint: train only from sensor sequences and local SE(2) labels.
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            after_ppo = time.perf_counter()
            metrics.update(supervisor.update())
            metrics["odo_schema"] = schema
            if cfg.get("park_reward"):
                metrics["park_reward"] = cfg["park_reward"]
            if cfg.get("park_control"):
                metrics["park_control"] = cfg["park_control"]
            if park_fmn is not None:
                park_fmn.observe(park_course.phase, metrics)
                metrics.update(park_fmn_windows=park_fmn.windows, park_fmn_switch=int(switched))
            metrics.update(odo_gain=supervisor.runtime.gain, odo_updates=supervisor.updates)
        if "toy" in cfg:
            metrics["geometry_weight"] = policy_snapshot.get("geometry_weight", 1.0)
            coeff = ppo.placement_weight if "placement" in cfg or "pff" in cfg else ppo.risk_field
            metrics["geometry_loss_coefficient"] = metrics["geometry_weight"] * coeff
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        if supervisor is not None:
            # Retain the aggregate update_s for throughput and historical logs.
            metrics.update(ppo_s=round(after_ppo-t1, 5), odo_update_s=round(t2-after_ppo, 5))
        if timings is not None:
            metrics.update(timings.metrics())
        if world > 1:
            metrics.update(world_size=world, num_envs_per_rank=n, global_num_envs=total_n)
            metrics["accepted_samples"] *= world
        metrics.update(collect_samples_per_s=round(total_n*steps/(t1-t0),1),
                       update_samples_per_s=round(total_n*steps/(t2-t1),1))
        # Null means no rejected minibatch. Older logs may omit the fields entirely.
        for key in ("stop_kl", "stop_exact_kl", "stop_kl_top_share"):
            metrics.setdefault(key, None)
        all_records = records = parallel.gather_episodes(records, n, device)
        if park_course is not None and root:
            records = park_course.update(all_records, metrics)
        if mixed:
            if world > 1 and root:
                parallel.record_mixed(task, all_records)
            records = mixed_metrics(metrics, all_records, parallel.global_levels(scene_levels), it)
            if readiness is None:
                gate.finish(runtime, metrics, records, env.curriculum.toy_count, cfg)
        metrics.update(iteration=it, samples=total_n*steps, episodes=len(records),
                       num_envs=total_n, steps=steps, lr=float(optimizer.param_groups[0]["lr"]),
                       level=env.curriculum.level, collect_s=round(t1-t0, 4),
                       update_s=round(t2-t1, 4), samples_per_s=round(total_n*steps/(t2-t0), 1),
                       foothold_control=cfg.get("foothold_control", "free"))
        summary = torch.stack((batch[5][..., 0].mean(), batch[5][..., 1].mean(),
                               batch[0]["grid"][:, :, 1].mean(), batch[0]["timing"][..., 1].mean(),
                               (batch[5][..., 1] > 0).float().mean()))
        keys = ("reward_stab", "reward_nav", "visible_fraction", "new_frame_fraction", "positive_nav_fraction")
        if cfg.get("leg_trial"):
            metrics["leg_trial"] = cfg["leg_trial"]
        if "placement_labels" in batch[0]:
            # Signed clearance is the same geometric reference across the four selectors.
            from .geometry_mask import frame_mean
            overlap = frame_mean((batch[0]["placement_labels"][..., 1] <= 0).float(), batch[0].get("_toy_mask"))
            summary = torch.cat((summary, overlap.reshape(1)))
            keys += ("candidate_overlap_fraction",)
        if "foothold_map" in batch[0]:
            # Fraction of leg-ticks with ANY evidence in their 5x5 lattices.
            # Not a confidence threshold or a locked-choice acceptance rate.
            from .isaac.course_progress import supported_leg_ticks
            summary = torch.cat((summary, supported_leg_ticks(
                batch[0]["foothold_map"], batch[0].get("_toy_mask"))))
            keys += ("front_evidence_fraction", "rear_evidence_fraction")
            if readiness is not None:
                summary = torch.cat((summary, batch[0]["_toy_mask"].sum().reshape(1)))
                keys += ("precision_toy_frames",)
        summary = parallel.rollout_summary(summary, keys)
        metrics.update(zip(keys, summary.tolist(), strict=True))
        if cfg.get("foothold_control") == "spatial":
            # The second channel includes remembered evidence in this mode.
            metrics["grid_mean_support"] = metrics.pop("visible_fraction")
            metrics["spatial_ttl_s"] = cfg.get("spatial_ttl_s", 6.0)
        if torch.device(device).type == "cuda":
            metrics["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20)
            metrics["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device)/2**20)
        metrics["accepted_update_samples_per_s"] = round(metrics["accepted_samples"] / (t2 - t1), 1)
        # The previous full interval includes logging, saving and synchronization.
        if previous_start is not None:
            metrics["previous_iter_wall_s"] = round(t0 - previous_start, 4)
        previous_start = t0
        tune_lr(train, optimizer, metrics)
        if experiment:
            metrics["experiment_id"] = experiment["experiment_id"]
            metrics["method"] = experiment["method"]
        if hasattr(env.curriculum, "stage_name"):
            metrics["stage"] = metrics.get("park_phase", env.curriculum.stage_name)
            metrics["toy_count"] = env.curriculum.toy_count
            if "toy" in cfg:
                from .isaac.course_progress import progress
                metrics.update(progress(env.curriculum, cfg["toy"]["scene"]["name"] != "curriculum"))
                if env.curriculum.stage_name == "toys":
                    metrics["rear_clean_min"] = cfg["toy"]["curriculum"].get("rear_clean_min")
                metrics["random_shapes"] = cfg["toy"]["scene"].get("random_shapes", False)
                metrics["layout_seed"] = cfg["toy"]["scene"].get("layout_seed")
                metrics["strict_zero_collision"] = cfg["toy"]["curriculum"].get("strict_zero_collision", False)
        if records:
            for reason in ("success", "failure", "timeout"):
                metrics[reason + "_rate"] = sum(r["reason"] == reason for r in records)/len(records)
            for key in ("slip_m_s", "phase_mae", "distance_m", "peak_sampled_n"):
                metrics[key] = sum(r[key] for r in records)/len(records)
            for key in ("toy_events","reached","settled","light_touch_ok","zero_collision","odom_error_m","precision_qualified"):
                values = [r[key] for r in records if key in r]
                if values:
                    metrics[key]=sum(values)/len(values)
            if "toy" in cfg:
                from .isaac.contact_audit import contact_metrics

                metrics.update(contact_metrics(records))
            if any("toy_peak_n" in r for r in records):
                metrics["toy_peak_n"]=max(r.get("toy_peak_n",0) for r in records)
            if "placement" in cfg or "pff" in cfg:
                from .isaac.placement_summary import aggregate

                metrics.update(aggregate(records))
        passed = False
        if readiness is not None and root:
            for key in ("actor_control", "actor_variant", "actor_condition_width", "clock_gait",
                        "clock_gait_width", "field_gain", "warmup_schema"):
                if key in cfg:
                    metrics[key] = cfg[key]
            metrics.setdefault("precision_short_goal", False)
            formal = [] if metrics["precision_short_goal"] else records
            if formal and cfg.get("clock_ik_weight", 0.0) != 0.0:
                raise RuntimeError("Formal Park evaluation requires IK to be disabled")
            passed = readiness.update(formal, metrics)
            cfg["precision_gate"] = readiness.snapshot()
        if root:
            if all_records:
                append_episodes(out / "episodes.jsonl", it, all_records)
            print(write_json(out / "metrics.jsonl", metrics, append=True), flush=True)
            if passed or it % train["save_every"] == 0 or it == end:
                if "toy" in cfg:
                    cfg["camera_ticks"] = env.env.command_manager.get_term("goal").state.camera.total_steps
                save(latest, cfg, it, model, optimizer, env.curriculum,
                     gru_odom=supervisor.checkpoint() if supervisor is not None else odom_saved)
                if passed:
                    save(out / "passed.pt", cfg, it, model, optimizer, env.curriculum,
                         gru_odom=supervisor.checkpoint())
        passed = parallel.finish_iteration(passed, park_course, env.curriculum)
        if passed and readiness.stage != "field":
            break
        del batch, policy_snapshot


if __name__ == "__main__":
    main()
