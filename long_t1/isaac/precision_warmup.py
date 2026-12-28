"""Supervised warm-ups with an immutable source actor and disjoint layout banks."""

import time

import torch
from torch.nn import functional as F

from ..experiment import record_run
from ..k_lead import lead_loss, lead_targets
from ..odom_runtime import attach_odom
from ..placement import MAX_GAP
from ..run import append_episodes, on_device, save, write_json
from .layout_bank import warmup_holdout
from .leg_outcomes import label_outcomes
from .precision_control import StepRequests
from .warmup_gate import Gate, binary_stats, geometry_stats

MODULES = {
    "geometry": ("predict", "path", "local"),
    "event": ("event", "context"),
    "lead": ("lead",),
}


@torch.no_grad()
def rollout(env, controller, obs, state, requests, steps):
    """Collect the parent policy once. Keep only the pre-action features needed by the heads."""
    features, maps, labels, routes, ends, events, peaks, rows = ([] for _ in range(8))
    inactive = torch.zeros(1, state.size(1), device=state.device, dtype=torch.bool)
    active = state[-1, :, :20].reshape(-1, 4, 5)[..., 0] > 0
    for _ in range(steps):
        if requests is not None:
            obs["step_request"] = requests.step(obs["phase"], obs["goal"])
            labels.append(obs["placement_labels"].clone())
        maps.append(obs["foothold_map"].clone())
        action, state, y, _, _, _, route = controller._actor(
            obs, state, inactive, trace=env.placement_trace
        )
        features.append(y[0])
        obs, _, failed, timeout, records = env.step(action[0])
        obs = on_device(obs, state.device)
        ended = failed | timeout
        state = state.masked_fill(ended[None, :, None], 0)
        rows.extend(records)
        if requests is not None:
            requests.armed.masked_fill_(ended[:, None], False)
        else:
            routes.append(route)
            ends.append(ended)
            events.append(env.placement_trace.leg_events)
            peaks.append(env.placement_trace.leg_peak_n)
    data = {"y": torch.stack(features), "foothold_map": torch.stack(maps)}
    if requests is not None:
        data["geometry"] = torch.stack(labels)
    else:
        done = torch.stack(ends)
        data["route"] = torch.stack(routes)
        data["event"] = label_outcomes(data["route"], active, torch.stack(events), done)
        # Both warm-ups are fixed, randomized L0. There are no empty environments.
        data["lead"] = lead_targets(torch.stack(peaks), done, torch.ones_like(done))
    return data, obs, state, rows


def geometry_loss(raw, labels, evidence):
    """Favor observed and unsafe candidates without making unknown terrain safe."""
    gap, swept = raw.chunk(2, -1)
    target_gap, target_path = labels[..., 1:].unbind(-1)
    margin = F.smooth_l1_loss(
        gap.tanh(), target_gap / MAX_GAP, beta=0.125, reduction="none"
    )
    path = F.binary_cross_entropy_with_logits(swept, target_path, reduction="none")
    unsafe = (target_gap < 0.010) | (target_path >= 0.35)
    weights = (1.0 + 3.0 * unsafe.float()) * torch.where(evidence[..., 1] > 0, 1.0, 0.1)
    return ((margin + 0.5 * path) * weights).sum() / weights.sum().clamp_min(1)


def scores(head, batch, kind):
    y = batch["y"]
    if kind == "lead":
        return head.lead(y)
    raw = head.scores(
        y.flatten(0, 1), {"foothold_map": batch["foothold_map"].flatten(0, 1)}
    )
    raw = raw.unflatten(0, y.shape[:2])
    if kind == "geometry":
        return raw
    # Only the actually executed offset owns its outcome.
    return raw[..., 50:].gather(-1, batch["route"][..., 1:2].long()).squeeze(-1)


def _loss(kind, raw, data):
    if kind == "geometry":
        return geometry_loss(raw, data[kind], data["foothold_map"])
    if kind == "lead":
        return lead_loss(raw, data[kind])
    target = data[kind]
    valid = target >= 0
    bce = F.binary_cross_entropy_with_logits(raw, target.clamp_min(0), reduction="none")
    return bce.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


class Supervision:
    """Never update PPO, the GRU, a passed predictor, or support from validation rows."""

    def __init__(self, cfg, model):
        train = cfg["train"]
        self.n = train["num_envs"]
        self.batches = train["minibatches"]
        self.device = train["device"]
        self.head = model.placement
        holdout = warmup_holdout(self.n, self.device)
        self.train = (~holdout).nonzero().flatten()
        self.val = holdout.nonzero().flatten()
        model.eval().requires_grad_(False)
        kinds = (
            ("geometry",) if cfg["warmup_stage"] == "geometry" else ("event", "lead")
        )
        self.gates = {kind: Gate(kind, cfg["precision_smoke"]) for kind in kinds}
        self.groups = {}
        for kind in kinds:
            params = [
                p
                for name in MODULES[kind]
                for p in getattr(self.head, name).parameters()
            ]
            for param in params:
                param.requires_grad_(True)
            self.groups[kind] = params
        self.optimizer = torch.optim.Adam(
            [{"params": params} for params in self.groups.values()], lr=train["lr"]
        )

    @property
    def passed(self):
        return all(g.passed for g in self.gates.values())

    def update(self, data, iteration):
        if any(x.requires_grad for x in data.values()):
            raise ValueError("Warm-up features must come from the frozen actor")
        train = {k: v.index_select(1, self.train) for k, v in data.items()}
        val = {k: v.index_select(1, self.val) for k, v in data.items()}
        metrics = {"warmup_holdout_envs": self.val.numel()}
        active = []
        for kind, gate in self.gates.items():
            if gate.passed:
                continue
            if kind != "geometry":
                count = int((train[kind] >= 0).sum())
                metrics[f"warmup_{kind}_train_count"] = count
                if count == 0:
                    continue
            if kind == "event":
                self.head.count_executions(train["route"], train[kind])
            active.append(kind)

        # A rollout is trained once. Split by time to avoid tiny per-lane batches.
        losses = {kind: [] for kind in active}
        t = data["y"].size(0)
        if active:
            order = torch.randperm(t, device=self.device)
            for ids in order.tensor_split(min(t, self.batches)):
                b = {k: v.index_select(0, ids) for k, v in train.items()}
                self.optimizer.zero_grad(set_to_none=True)
                for kind in active:
                    loss = _loss(kind, scores(self.head, b, kind), b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.groups[kind], 1.0, error_if_nonfinite=True
                    )
                    losses[kind].append(loss.detach())
                self.optimizer.step()
        with torch.no_grad():
            for kind, gate in self.gates.items():
                prefix = f"warmup_{kind}_"
                if kind in active:
                    metrics[prefix + "loss"] = float(torch.stack(losses[kind]).mean())
                    predicted = scores(self.head, val, kind)
                    stats = (
                        geometry_stats(predicted, val[kind], val["foothold_map"])
                        if kind == "geometry"
                        else binary_stats(predicted, val[kind])
                    )
                    if gate.update(stats, iteration):
                        for p in self.groups[kind]:
                            p.grad = None
                            p.requires_grad_(False)
                current = gate.preview() or gate.last
                metrics.update({prefix + k: v for k, v in current.items()})
                metrics[prefix + "pending"] = gate.pending
                metrics[prefix + "windows"] = gate.windows
                metrics[prefix + "passed"] = int(gate.passed)
        return metrics


def warmup(env, cfg, model, controller, out, initial_odom):
    stage, train = cfg["warmup_stage"], cfg["train"]
    n, steps, device = train["num_envs"], train["steps"], train["device"]
    smoke = cfg["precision_smoke"]
    task = env.env.command_manager.get_term("goal").state
    if (
        task.scene_name != "toy_l0_4"
        or task.mixed
        or task.layouts is None
        or task.layouts.holdout is None
        or not torch.equal(task.layouts.holdout, warmup_holdout(n, device))
    ):
        raise RuntimeError("Warm-up requires disjoint randomized L0 layout banks")
    runtime = attach_odom(task.odom, {"config": cfg, "gru_odom": initial_odom})
    runtime.model.requires_grad_(False)
    task.camera.total_steps = cfg.get("camera_ticks", 0)
    requests = StepRequests(n, device, train["seed"]) if stage == "geometry" else None
    fit = Supervision(cfg, model)
    cfg["toy_outcome_schema"] = "settled-v1"
    record_run(out, cfg, 0, train["iterations"], curriculum=env.curriculum)
    write_json(out / "settings_0000000.json", cfg)
    obs = on_device(env.reset(), device)
    state = controller.initial_actor_state(n)
    gpu = torch.device(device).type == "cuda"
    for it in range(1, train["iterations"] + 1):
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        data, obs, state, records = rollout(
            env, controller, obs, state, requests, steps
        )
        if gpu:
            torch.cuda.synchronize(device)
        split = time.perf_counter()
        metrics = fit.update(data, it)
        del data
        if gpu:
            torch.cuda.synchronize(device)
            metrics.update(
                peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
            )
        passed = fit.passed
        last = it == train["iterations"]
        status = (
            "smoke"
            if smoke
            else "passed"
            if passed
            else "exhausted"
            if last
            else "training"
        )
        metrics.update(
            iteration=it,
            samples=n * steps,
            steps=steps,
            num_envs=n,
            episodes=len(records),
            collect_s=split - start,
            update_s=time.perf_counter() - split,
            lr=train["lr"],
            warmup_stage=stage,
            warmup_schema=cfg["warmup_schema"],
            random_shapes=True,
            layout_seed=cfg["isaac"]["layout_seed"],
            warmup_limit=cfg["warmup_limit"],
            warmup_status=status,
            warmup_passed=int(passed),
            toy_count=4,
            level=0,
            stage="toys",
            odo_gain=runtime.gain,
            odo_updates=initial_odom.get("updates", 0),
            actor_control=cfg["actor_control"],
            actor_variant=cfg["actor_variant"],
            actor_condition_width=cfg["actor_condition_width"],
        )
        if records:
            append_episodes(out / "episodes.jsonl", it, records)
        print(write_json(out / "metrics.jsonl", metrics, append=True), flush=True)
        if passed or last or it % train["save_every"] == 0:
            cfg["warmup_iteration"] = it
            cfg.setdefault("warmup_gates", {}).update(
                {k: g.snapshot() for k, g in fit.gates.items()}
            )
            cfg["camera_ticks"] = task.camera.total_steps
            for name in ("latest", "passed") if passed else ("latest",):
                save(
                    out / (name + ".pt"),
                    cfg,
                    it,
                    model,
                    fit.optimizer,
                    env.curriculum,
                    gru_odom=initial_odom,
                )
        if passed:
            return
    if not smoke:
        missing = ", ".join(k for k, g in fit.gates.items() if not g.passed)
        raise SystemExit(
            f"{stage} exhausted its budget. Not ready: {missing}. See {out / 'metrics.jsonl'}"
        )
