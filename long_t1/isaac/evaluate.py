"""One independent evaluation episode per parallel Isaac Lab world."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ..run import (
    add_phase_args,
    make_model,
    phase_overrides,
    setup,
    upgrade_tof,
    write_json,
)
from ..terrain import SCENES
from .launcher import launch
from .toy_register import launch_toy
from .toy_world import BOOTSTRAP_SCENES, TOY_SCENES

EVAL_SCENES = TOY_SCENES + BOOTSTRAP_SCENES


def _park_ab_config(data, version, scene, gain):
    """Counterfactual only. The model and saved checkpoint stay unchanged."""
    from ..odom_runtime import FMN_SCHEMA
    from .precision_control import PARK_CONTROLS

    cfg = data["config"]
    if cfg.get("clock_gait") and version != "v5":
        raise ValueError("Clock gait requires brake-v5. Use the saved controller for evaluation.")
    if (
        f"park-{version}" not in PARK_CONTROLS
        or scene != "toy_empty_full"
        or gain not in (0, 1)
        or cfg.get("precision_stage") != "park"
        or cfg.get("park_reward") not in PARK_CONTROLS
        or cfg.get("gru_odom", {}).get("schema") != FMN_SCHEMA
        or (data.get("gru_odom") or {}).get("updates", 0) < 1
    ):
        raise ValueError("Brake A/B needs Park v3/v4/v5 with trained FMN, toy_empty_full and gain 0 or 1")
    cfg["park_reward"] = "park-" + version
    cfg.pop("park_control", None)
    if control := PARK_CONTROLS[cfg["park_reward"]]:
        cfg["park_control"] = control


def _park_initial_digest(task, runtime):
    """Hash ordered lanes before action 0. Ground truth never enters model.act."""
    phase = task.clock.observe().phase
    if (
        not runtime.replaces_step
        or runtime.defer_shadow
        or runtime.clock_tick.any()
        or not torch.equal(runtime.clock_origin, phase[:, :2])
        or not torch.isfinite(runtime.hidden).all()
    ):
        raise RuntimeError("FMN recurrence was not primed from the initial sensor frame")
    robot = task._robot.data
    tensors = [
        task.goals,
        task.limit,
        phase,
        robot.root_link_pose_w.torch,
        robot.root_link_vel_w.torch,
        robot.joint_pos.torch,
        robot.joint_vel.torch,
        runtime.last_features,
    ]
    if task.dr is not None:
        dr = task.dr
        tensors.extend([dr.goal_bias, dr.bias, dr.lag, dr.friction, dr.restitution, dr.next_push])
        tensors.extend([task.camera.params, task.camera.lag])
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluation_ticks(cfg, iteration, mode):
    """Match the training checkpoint or use the completed visual curriculum."""
    if mode == "full":
        return int(cfg["toy"]["domain_randomization"]["visual"]["ramp_control_steps"])
    if mode == "checkpoint":
        return int(cfg.get("camera_ticks", iteration * cfg["train"]["steps"]))
    if mode == "clean":
        return 0
    raise ValueError(mode)


@torch.no_grad()
def evaluate(
    checkpoint,
    *,
    episodes=8,
    scene="flat",
    device="cuda:0",
    seed=3029,
    output=None,
    layout_seed=None,
    dr_mode="full",
    odom_gain=None,
    spatial_ttl_s=None,
    layout_variant=None,
    random_shapes=None,
    episode_report=None,
    knee_ab=False,
    park_ab=None,
    park_probe=None,
    park_goals=None,
    disable_event_ranking=False,
    expected_iteration=None,
    **overrides,
):
    if episodes < 1 or scene not in SCENES + EVAL_SCENES:
        raise ValueError("select a fixed scene and positive episode count")
    if output and Path(output).suffix.lower() != ".json":
        raise ValueError("expected a .json result file")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = data["config"]
    if park_probe is not None:
        from .park_probe import BrakeProbe, ProbeCourse, probe_config

        park_ab, odom_gain = probe_config(cfg, park_probe, dr_mode, park_ab, odom_gain, park_goals)
    elif park_goals is not None:
        raise ValueError("--park-goals is limited to --park-probe")
    if park_ab is not None:
        _park_ab_config(data, park_ab, scene, odom_gain)
    cfg.pop("warmup_stage", None)  # Evaluation uses its own independent layout bank.
    if cfg.get("leg_trial") == "precision" and scene not in BOOTSTRAP_SCENES:
        raise ValueError("Commanded foothold test needs an empty scene such as toy_empty_full")
    if expected_iteration is not None and data["iteration"] != expected_iteration:
        raise ValueError(f"Expected iteration {expected_iteration}, loaded {data['iteration']} from {checkpoint}")
    if knee_ab and (scene not in TOY_SCENES or not cfg.get("toy", {}).get("curriculum", {}).get("staged")):
        raise ValueError("Knee A/B requires a staged toy checkpoint and a fixed toy level")
    upgrade_tof(cfg)
    from .course_progress import set_memory_ttl
    set_memory_ttl(cfg, spatial_ttl_s)
    if cfg.get("backend") != "isaaclab":
        raise ValueError("expected an Isaac Lab checkpoint")
    if odom_gain is not None and ("toy" not in cfg or "gru_odom" not in cfg or not 0 <= odom_gain <= 1):
        raise ValueError("Use --odom-gain in [0,1] with a fitted T1 toy checkpoint")
    cfg["train"].update(device=device, num_envs=episodes)
    if "toy" in cfg:
        cfg["isaac"]["knee_ab"] = bool(knee_ab)
        if dr_mode not in ("full", "checkpoint", "clean"):
            raise ValueError("Choose full, checkpoint or clean DR")
        cfg["isaac"]["evaluation_dr"] = dr_mode
        if layout_variant is not None:
            if layout_variant < 0 or random_shapes is False:
                raise ValueError("Pinned variants need random shapes and a nonnegative ID")
            random_shapes = True
        if random_shapes is not None:
            cfg["toy"]["scene"]["random_shapes"] = random_shapes
        cfg["toy"]["scene"]["layout_variant"] = -1 if layout_variant is None else layout_variant
        if scene not in EVAL_SCENES:
            raise ValueError("Use a toy scene such as toy_l0_4 or toy_l11_96")
        cfg["toy"]["scene"].update(name=scene, layout_seed=seed if layout_seed is None else layout_seed)
    else:
        cfg["task"]["scene"] = scene
    cfg["isaac"].update(layout_seed=seed if layout_seed is None else layout_seed, warmup=False)
    phase_overrides(cfg, overrides)
    setup(device, 1, seed)
    model = make_model(cfg, device).eval()
    model.load_state_dict(data["model"])
    if disable_event_ranking:
        if cfg.get("leg_trial") != "field":
            raise ValueError("--disable-event-ranking requires a field checkpoint")
        # In-memory counterfactual. Preserve the same geometry, policy and layout.
        # Keep event support for the risk/full direct actor inputs.
        model.placement.event_ranking = False
    iteration = data["iteration"]
    # Release training-only optimizer moments and duplicate model tensors before
    # constructing the simulator and the static geometry maps.
    odom_data = {"config": cfg, "gru_odom": data.get("gru_odom")}
    del data
    rows = {}
    probe = None
    launcher = launch_toy if "toy" in cfg else launch
    with launcher(cfg, seed) as env:
        if "toy" in cfg:
            from ..odom_runtime import attach_odom
            task = env.command_manager.get_term("goal").state
            if park_probe is not None:
                task.park_course = ProbeCourse(task.levels, park_goals, seed, iteration)
                probe = BrakeProbe(model.log_std, park_probe, episodes, seed)
            elif park_ab is not None:
                from .park_course import ParkCourse

                task.park_course = ParkCourse(task.levels, brake_drill=False)
                task.park_course.phase = "brake"
            runtime = attach_odom(task.odom, odom_data, gain=odom_gain)
            if runtime is not None:
                cfg["isaac"]["evaluation_odom_gain"] = runtime.gain
            camera = task.camera
            # The first reset samples DR once for the whole evaluation episode.
            camera.total_steps = evaluation_ticks(cfg, iteration, dr_mode)
            cfg["isaac"]["evaluation_camera_ticks"] = camera.total_steps
        obs, _ = env.reset()
        if park_ab is not None:
            initial_digest = _park_initial_digest(task, runtime)
        state = model.initial_state(episodes)
        if "pff" not in cfg:
            state = model.initial_actor_state(episodes)
        initial = env.command_manager.get_command("goal").tolist()
        trace = getattr(env.command_manager.get_term("goal").state, "placement_trace", None)
        while len(rows) < episodes:
            action, state = model.act(obs["policy"], state, placement_trace=trace)
            if probe is not None:
                probe.observe(task, obs["policy"]["goal"])
                action = probe.action(action)
            obs, _, term, trunc, extras = env.step(action)
            if probe is not None:
                probe.active &= ~(term | trunc)
            finished = extras["episodes"]
            for row in finished:
                idx = row["env"]
                if idx not in rows:
                    rows[idx] = dict(goal=initial[idx], **row)
            if finished and len(rows) < episodes:
                done = term | trunc
                state = state.masked_fill(done[None, :, None], 0.0)
    results = [rows[i] for i in range(episodes)]
    if probe is not None:
        probe.finish(results)
    summary = {
        name + "_rate": sum(r["reason"] == name for r in results) / episodes
        for name in ("success", "failure", "timeout")
    }
    for metric, field in [
        ("capture_rate", "captured"),
        ("mean_distance_m", "distance_m"),
        ("mean_duration_s", "duration_s"),
        ("phase_mae", "phase_mae"),
        ("slip_m_s", "slip_m_s"),
        ("mean_peak_sampled_n", "peak_sampled_n"),
    ]:
        summary[metric] = sum(r[field] for r in results) / episodes
    for key in (
        "toy_events",
        "toy_peak_n",
        "reached",
        "settled",
        "light_touch_ok",
        "zero_collision",
        "precision_qualified",
        "odom_error_m",
    ):
        if key in results[0]:
            summary[key] = sum(r[key] for r in results) / episodes
    if "placement" in cfg or "pff" in cfg:
        from .placement_summary import aggregate

        summary.update(aggregate(results))
    if "toy" in cfg:
        from .contact_audit import contact_metrics

        summary.update(contact_metrics(results))
        summary["toy_count"] = results[0].get("toy_count")
        summary["layout_seed"] = cfg["isaac"]["layout_seed"]
        summary["random_shapes"] = cfg["toy"]["scene"].get("random_shapes", False)
        summary["layout_variant"] = layout_variant
        if cfg.get("foothold_control") == "spatial":
            summary["spatial_ttl_s"] = cfg.get("spatial_ttl_s", 6.0)
        if "precision_qualified" in summary:
            summary["rear_clean_min"] = cfg["toy"]["curriculum"]["rear_clean_min"]
    if "evaluation_odom_gain" in cfg["isaac"]:
        summary["odom_gain"] = cfg["isaac"]["evaluation_odom_gain"]
    if park_ab is not None:
        summary.update(park_ab=park_ab, park_initial_sha256=initial_digest)
    if probe is not None:
        summary["park_probe"] = park_probe
    if cfg.get("precision_stage"):
        if cfg.get("actor_control"):
            if cfg.get("clock_gait"):
                summary.update(clock_gait=cfg["clock_gait"], clock_gait_width=cfg["clock_gait_width"])
            for key in ("actor_control", "actor_variant", "actor_condition_width"):
                summary[key] = cfg[key]
        summary["precision_stage"] = cfg["precision_stage"]
        summary["precision_smoke"] = cfg["precision_smoke"]
    if cfg.get("leg_trial"):
        summary["leg_trial"] = cfg["leg_trial"]
        if cfg["leg_trial"] == "field":
            summary["event_ranking_enabled"] = not disable_event_ranking
    if knee_ab:
        if not all("knee_recovery" in row for row in results):
            raise RuntimeError("Knee A/B was requested but did not run")
        summary["knee_releases"] = sum(row["knee_recovery"] is not None for row in results)
    if output:
        path = Path(output)
        path.parent.mkdir(exist_ok=True, parents=True)
        write_json(
            path,
            {
                "iteration": iteration,
                "placement": cfg.get("placement"),
                "foothold_control": cfg.get("foothold_control", "free"),
                "pff": cfg.get("pff"),
                "seed": seed,
                "scene": scene,
                "isaac": cfg["isaac"],
                "camera": cfg["camera"],
                "phase": cfg["phase"],
                "summary": summary,
                "initial_phase": cfg["robot"]["initial_phase"],
                "episodes": results,
            },
        )
    if episode_report is not None:
        episode_report([dict(iteration=iteration, **r) for r in results])
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected-iteration", type=int, help="Reject a different snapshot before simulation")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--seed", type=int, default=3029)
    p.add_argument("--layout-seed", type=int)
    p.add_argument("--random-shapes", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--layout-variant", type=int, help="Pin an unshifted random layout")
    p.add_argument("--spatial-ttl-s", type=float, help="Spatial memory lifetime override for this evaluation only")
    p.add_argument(
        "--dr-mode",
        choices=("full", "checkpoint", "clean"),
        default="full",
        help="Toy evaluation only. Full uses the final visual ramp and level-specific DR mix.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scene", choices=SCENES + EVAL_SCENES, default="flat")
    p.add_argument("--output", type=Path)
    p.add_argument("--park-probe", choices=("mean", "sample"), help="Frozen original Park policy")
    p.add_argument("--park-goals", type=Path, help="Clean mean reference for paired goals")
    p.add_argument("--park-ab", choices=("v3", "v4", "v5"), help="Fixed short Park brake evaluation")
    p.add_argument("--disable-event-ranking", action="store_true",
                   help="Field only. Remove empirical reranking for this evaluation.")
    p.add_argument("--odom-gain", type=float, help="Evaluate a fitted GRU at a different gain without changing its checkpoint.")
    add_phase_args(p)
    print(json.dumps(evaluate(**vars(p.parse_args(argv))), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
