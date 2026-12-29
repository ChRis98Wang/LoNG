"""Horizon-split PPO with wired 2D Risk Field auxiliary loss and grad-norm logging."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .geometry_mask import frame_mean
from .model import mirror_action
from .parallel import active as parallel_active
from .parallel import sync_gradients


@dataclass(frozen=True)
class PPOConfig:
    epochs: int = 5
    minibatches: int = 4
    gamma: tuple[float, float] = (0.95, 0.997)
    lam: tuple[float, float] = (0.95, 0.97)
    clip: float = 0.2
    value_clip: float = 0.5
    entropy: float = 0.015
    reconstruction: float = 2.0
    symmetry: float = 0.5
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    risk_field: float = 0.25
    risk_edge_threshold_m: float = 0.015
    placement_weight: float = 0.5

    def __post_init__(self):
        if not isfinite(self.placement_weight) or self.placement_weight <= 0:
            raise ValueError("placement_weight must be positive and finite")
        if not isfinite(self.risk_field) or self.risk_field < 0:
            raise ValueError("risk weight must be finite and nonnegative")


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, cfg=PPOConfig()):
    """[T,B,2] values, [T,B] flags. next_values must use the pre-reset observation."""
    if rewards.shape != values.shape or next_values.shape != values.shape or (
        values.shape != (*terminated.shape, 2) or truncated.shape != terminated.shape
    ):
        raise ValueError("expected [T,B,2] returns and [T,B] episode flags")
    gamma = rewards.new_tensor(cfg.gamma)
    trace = gamma * rewards.new_tensor(cfg.lam)
    delta = rewards + gamma * next_values.masked_fill(terminated[..., None], 0) - values
    end = (terminated | truncated)[..., None]
    carry = torch.zeros_like(delta[0])
    adv = torch.empty_like(delta)
    for t in reversed(range(len(delta))):
        carry = delta[t] + trace * carry.masked_fill(end[t], 0)
        adv[t] = carry
    return adv, adv + values


def clipped_policy(ratio, advantages, clip):
    """Clip the two objectives before summing, even when their signs disagree."""
    r = ratio[..., None]
    loss = torch.maximum(-r * advantages, -r.clamp(1 - clip, 1 + clip) * advantages)
    return loss.mean(dim=(0, 1))


def terrain_loss(predicted, terrain):
    """Supervise even occluded cells from terrain truth. Edge weights are T1 choices."""
    target = terrain[..., 0, :27, 5:25]
    heights = F.smooth_l1_loss(predicted, target, beta=0.05, reduction="none")
    error = (heights * (1 + (target.abs() > 0.05).float())).mean()
    for axis in (-2, -1):
        diff = target.diff(dim=axis)
        edges = F.smooth_l1_loss(predicted.diff(dim=axis), diff, beta=0.025, reduction="none")
        error = error + 0.5 * (edges * (1 + (diff.abs() > 0.02).float())).mean()
    return error


def risk_field_loss(logits, terrain, edge_threshold_m: float = 0.015, *, legacy_pooling=False, mask=None):
    """Supervise occupied cell centres. Only the actor applies footprint geometry."""
    target = (terrain[..., 0, :27, 5:25] > edge_threshold_m).to(logits.dtype)
    if legacy_pooling:
        # Preserve the old labels and metrics on unversioned checkpoint resumes.
        core = target.reshape(-1, 1, 27, 20)
        ring1 = F.max_pool2d(core, 3, stride=1, padding=1)
        ring2 = F.max_pool2d(ring1, 3, stride=1, padding=1)
        target = torch.maximum(core, torch.maximum(0.55 * ring1, 0.20 * ring2)).reshape_as(target)
    loss = frame_mean(F.binary_cross_entropy_with_logits(logits, target, reduction="none"), mask)
    with torch.no_grad():
        brier = frame_mean((torch.sigmoid(logits) - target).square(), mask)
    return loss, brier


@torch.no_grad()
def _exact_kl(old_mean, old_std, out):
    """Mean KL(old || new) of the 12-D diagonal Gaussians before action clamping."""
    std = out.dist.stddev
    log_var_ratio = 2 * (old_std / std).log()
    shift = ((old_mean - out.mean) / std).square()
    return 0.5 * (shift + (log_var_ratio.expm1() - log_var_ratio)).sum(-1).mean()


def _legacy_total_norm(grads):
    """PyTorch 2.4 lacks the public split norm/clipping helpers."""
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))


def _legacy_clip_grads(params, max_norm, norm):
    """Apply the same epsilon and cap as clip_grad_norm_ without another readback."""
    scale = (float(max_norm) / (norm + 1e-6)).clamp(max=1.0)
    for param in params:
        if param.grad is not None:
            param.grad.mul_(scale)


@torch.no_grad()
def _clip_groups(groups, max_norm, *, supervised=None, invalid_loss=None):
    """Keep independent clip coefficients with one host check per accepted batch.

    The trainable groups are disjoint and colocated. Skip groups with no grads
    (e.g. frozen Risk) because the norm of an empty list is a CPU scalar.
    """
    total_norm = getattr(torch.nn.utils, "get_total_norm", _legacy_total_norm)
    clip_grads = getattr(torch.nn.utils, "clip_grads_with_norm_", _legacy_clip_grads)
    norms = {}
    for key, params in groups.items():
        grads = [p.grad for p in params if p.grad is not None]
        if grads:
            norms[key] = total_norm(grads)
    if not norms:
        return norms
    finite = torch.isfinite(torch.stack(tuple(norms.values()))).all()
    if invalid_loss is not None:
        finite = finite & (invalid_loss == 0)
    supervised = supervised or {}
    ok, *enabled = torch.stack((finite, *supervised.values())).tolist()
    if not ok:
        raise RuntimeError("PPO loss or gradient norm is non-finite")
    # Slicing concatenated logits can produce zero gradients for unrelated
    # heads. Only grad=None also skips Adam momentum and the step counter.
    for key, active in zip(supervised, enabled, strict=True):
        if not active:
            for p in groups[key]:
                p.grad = None
            norms.pop(key, None)
    for key, norm in norms.items():
        clip_grads(groups[key], max_norm, norm)
    return norms


def update(m, optimizer, obs, state0, actions, logp, values, rewards, next_values,
           terminated, truncated, cfg=PPOConfig(), *, old_mean=None, old_std=None, geometry_weight=1.0,
           clock_ik=None):
    """Use whole environments as minibatch units, never shuffled time steps."""
    parallel = parallel_active()
    if parallel:
        from . import ppo_parallel
    if cfg.epochs < 1 or cfg.minibatches < 1:
        raise ValueError("epochs and minibatches must be positive")
    if clock_ik is not None:
        from .ik_guidance import imitation_loss

        ik_weight, ik_ref, ik_valid = clock_ik
        if (not 0 < ik_weight <= 1 or getattr(m, "precision_stage", None) != "park"
                or m.clock_gait is None or ik_ref.shape != actions.shape
                or ik_valid.shape != (*logp.shape, 4)):
            raise ValueError("Invalid clock IK batch for Park")
    if logp.shape != terminated.shape or actions.shape != (*logp.shape, 12):
        raise ValueError("expected logp [T,B] and raw actions [T,B,12]")
    risk = getattr(m, "risk_field", None)
    if risk is not None and risk.enabled != (cfg.risk_field > 0):
        raise ValueError("Set the same risk weight in make_model and PPO before collecting rollout actions")
    pff = hasattr(m, "_seq_pff_logits")
    if pff and (cfg.risk_field or not {"pff_labels", "pff_valid", "pff_routes"} <= obs.keys()):
        raise ValueError("PFF requires recorded memory routes, masked labels and no legacy risk field")
    placement = getattr(m, "placement", None)
    if placement is not None and (cfg.risk_field != 0 or "placement_labels" not in obs):
        raise ValueError("Placement requires its training labels and the old risk field disabled")
    if getattr(m, "locked", False) and "lock_route" not in obs:
        raise ValueError("Locked PPO requires the command actually used during collection")
    if getattr(m, "actor_variant", None) and "foot_condition" not in obs:
        raise ValueError("Foot-conditioned PPO requires the recorded actor input")
    adv, returns = gae(rewards, values, next_values, terminated, truncated, cfg)
    done = terminated | truncated
    n = actions.size(1)
    groups = {key: [] for key in ("actor", "decoder", "risk_field", "field", "placement", "stability", "navigation")}
    for name, p in m.named_parameters():
        prefix = name.split(".", 1)[0]
        groups[prefix if prefix in groups else "actor"].append(p)
    head_steps = {}
    if getattr(m, "actor_variant", None) and placement.predict is not None:
        # The direct Precision actor has no trainable motor correction in placement.
        heads = placement.supervision_groups()
        if set(groups.pop("placement")) != {p for params in heads.values() for p in params}:
            raise RuntimeError("Unassigned Precision prediction parameters")
        groups.update(heads)
        head_steps = dict.fromkeys(heads, 0)

    # Keep rollout telemetry independent of each placement head's accepted-batch metrics.
    rollout = {"raw_action_saturation": (actions.detach().abs() >= 1).float().mean()}
    has_snapshot = old_mean is not None and old_std is not None
    if has_snapshot:
        rollout["policy_std_min"] = old_std.detach().amin()
    # This training-only tensor must never reach the actor or its encoder.
    if getattr(placement, "whole_leg", False):
        # Measure real lock onsets, including refusals. Do not count a held
        # command every tick or report an unmasked proposal as an actual lock.
        route = obs["lock_route"]
        active = route[..., 0] > 0
        prior = state0[-1, :, :20].reshape(-1, 4, 5)[..., 0] > 0
        onset = active & ~torch.cat((prior[None], active[:-1] & ~done[:-1, :, None]))
        if "_toy_mask" in obs:
            onset &= obs["_toy_mask"][..., None]
        accepted = (onset & (route[..., 2] > 0)).sum().float()
        attempts = onset.sum().float()
        rollout.update(leg_attempts=attempts, leg_accepted=accepted,
                       leg_accept_rate=accepted / attempts.clamp_min(1))
    targets = None
    if getattr(placement, "event", None) is not None:
        # Training-only outcomes, never pass post-action information to the actor.
        obs = obs.copy()
        targets = obs.pop("_leg_targets")
        prob = obs.pop("_leg_logits").sigmoid()
        valid = targets >= 0
        count = valid.sum().float()
        denom = count.clamp_min(1)
        positive = (targets == 1).sum().float()
        rollout.update(
            leg_supervised=count, leg_positive=positive, leg_positive_rate=positive / denom,
            leg_predicted=(prob * valid).sum() / denom,
            leg_event_brier=((prob - targets).square() * valid).sum() / denom,
        )
    k_targets = None
    if getattr(placement, "lead", None) is not None:
        from .k_lead import lead_loss

        # These labels refer to future transitions. Never feed them into sequence().
        k_targets = obs.pop("_k_targets")
        predicted = obs.pop("_k_logits").sigmoid()
        valid = k_targets >= 0
        count = valid.sum().float()
        denom = count.clamp_min(1)
        rollout.update(
            k_lead_valid=count, k_lead_positive=(k_targets == 1).sum().float(),
            k_lead_predicted=(predicted * valid).sum() / denom,
            k_lead_brier=((predicted - k_targets).square() * valid).sum() / denom,
        )
    geometry = obs.get("_toy_mask")
    if geometry is not None:
        obs = {k: v for k, v in obs.items() if k != "_toy_mask"}
        rollout["geometry_sample_fraction"] = geometry.float().mean()
    if cfg.risk_field > 0 and "hazard" in obs:
        occupied = obs["hazard"][..., 0, :27, 5:25] > cfg.risk_edge_threshold_m
        rollout["hazard_positive_fraction"] = frame_mean(occupied.float(), geometry)
        del occupied
    if "foothold_map" in obs:
        confidence = obs["foothold_map"][..., 1]
        rollout["candidate_known_fraction"] = frame_mean((confidence > 0).float(), geometry)
        rollout["rear_candidate_known_fraction"] = frame_mean((confidence[:, :, 2:] > 0).float(), geometry)
    toy_counts = []
    totals = []
    counts = []
    diagnostics = {}
    minibatches = min(n, cfg.minibatches)
    accepted_samples = 0
    accepted_kls = []
    stop_kl = None
    for _ in range(cfg.epochs):
        order = torch.randperm(n, device=actions.device)
        for ids in order.tensor_split(minibatches):
            batch = {k: v[:, ids] for k, v in obs.items()}
            out, prediction, mirrored = m.sequence(batch, state0[:, ids].detach(), done[:, ids])
            new_logp = out.dist.log_prob(actions[:, ids])
            logratio = new_logp - logp[:, ids]
            ratio = logratio.exp()
            k3 = ratio.detach() - 1 - logratio.detach()
            kl = k3.mean()
            a = adv[:, ids]
            mask = geometry[:, ids] if geometry is not None else None
            geometry_scale = event_scale = lead_scale = 1.0
            if parallel:
                kl, a, scales, active_heads = ppo_parallel.minibatch(
                    kl, a, mask, targets[:, ids] if targets is not None else None,
                    k_targets[:, ids] if k_targets is not None else None,
                )
                geometry_scale, event_scale, lead_scale = scales.unbind()
            kl_value = kl.item()
            if not isfinite(kl_value):
                raise FloatingPointError("non-finite PPO ratio")
            reject = bool(totals) and cfg.target_kl > 0 and kl_value > cfg.target_kl
            if has_snapshot and (not totals or reject):
                key = "stop_exact_kl" if reject else "first_exact_kl"
                rollout[key] = _exact_kl(old_mean[:, ids], old_std, out)
            if reject:
                stop_kl = kl_value
                mass = k3.clamp_min(0)
                if parallel:
                    rollout.update(stop_kl_max=mass.amax(), stop_kl_mass=mass.sum())
                else:
                    rollout["stop_kl_top_share"] = mass.amax() / mass.sum()
                # No backward pass will release the saved activations of rejected batches.
                if placement is not None:
                    m._seq_placement = None
                if pff:
                    m._seq_pff_logits = None
                if risk is not None:
                    m._seq_risk_logits = None
                break
            if not parallel and a.size(0) * a.size(1) > 1:
                a = (a - a.mean((0, 1))) / (a.std((0, 1), unbiased=False) + 1e-8)
            policy = clipped_policy(ratio, a, cfg.clip)
            old, target = values[:, ids], returns[:, ids]
            limited = old + (out.value - old).clamp(-cfg.value_clip, cfg.value_clip)
            value = torch.maximum((out.value - target).square(), (limited - target).square())
            value = 0.5 * value.mean((0, 1))
            rec = terrain_loss(prediction, batch["terrain"])
            sym = F.mse_loss(mirrored, mirror_action(out.mean.detach()))
            entropy = out.dist.entropy().mean()
            if mask is not None:
                toy_counts.append(mask.sum())
            supervised = {}
            if head_steps:
                supervised["geometry"] = (
                    kl.new_tensor(geometry_weight > 0, dtype=torch.bool)
                    if mask is None else (toy_counts[-1] > 0) & (geometry_weight > 0)
                )
            risk_logits = getattr(m, "_seq_risk_logits", None)
            if cfg.risk_field > 0.0 and risk_logits is not None:
                rf_loss, rf_brier = risk_field_loss(
                    risk_logits, batch["hazard"], edge_threshold_m=cfg.risk_edge_threshold_m,
                    legacy_pooling=risk.legacy_pooling, mask=mask,
                )
            else:
                rf_loss = rec.new_zeros(())
                rf_brier = rec.new_zeros(())
            loss = (policy.sum() + value.sum() - cfg.entropy * entropy
                    + cfg.reconstruction * rec + cfg.symmetry * sym
                    + geometry_weight * cfg.risk_field * rf_loss * geometry_scale)

            if getattr(m, "precision_stage", None):
                # Discourage action saturation. Log-probs still
                # describe the raw Gaussian action, including near the goal.
                loss = loss + 0.02 * (out.mean.abs() - 0.85).relu().square().mean()
            if placement is not None and placement.predict is not None:
                aux, diagnostics = placement.auxiliary_loss(m._seq_placement, batch["placement_labels"], mask=mask)
                loss = loss + geometry_weight * cfg.placement_weight * aux * geometry_scale
                diagnostics["placement_loss"] = aux.detach()
                if targets is not None:
                    target = targets[:, ids]
                    event = placement.event_loss(m._seq_placement, batch["lock_route"], target)
                    loss = loss + 0.5 * cfg.placement_weight * event * event_scale
                    diagnostics["leg_event_loss"] = event.detach()
                    diagnostics["leg_loss_count"] = (target >= 0).sum().float()
                    if head_steps:
                        supervised["event"] = diagnostics["leg_loss_count"] > 0
            if pff:
                from .isaac.pff_labels import field_loss

                aux, diagnostics = field_loss(m._seq_pff_logits, batch["pff_labels"],
                                              batch["pff_valid"][..., 0])
                loss = loss + geometry_weight * cfg.placement_weight * aux
                diagnostics["pff_loss"] = aux.detach()
            if k_targets is not None:
                labels = k_targets[:, ids]
                warning = lead_loss(m._lead_logits, labels)
                loss = loss + 0.01 * warning * lead_scale
                diagnostics["k_lead_loss"] = warning.detach()
                diagnostics["k_lead_loss_count"] = (labels >= 0).sum().float()
                if head_steps:
                    supervised["lead"] = diagnostics["k_lead_loss_count"] > 0
            if clock_ik is not None:
                valid_legs = ik_valid[:, ids]
                ik_loss = imitation_loss(out.mean, ik_ref[:, ids], valid_legs)
                loss = loss + ik_weight * ik_loss
                diagnostics["clock_ik_loss"] = ik_loss.detach()
                diagnostics["clock_ik_valid_fraction"] = valid_legs.float().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            invalid_loss = None
            if parallel:
                # A missing label must not advance Adam on only some ranks.
                for j, head in enumerate(("geometry", "event", "lead")):
                    if head in supervised:
                        supervised[head] = active_heads[j]
                if "geometry" in supervised and geometry_weight <= 0:
                    supervised["geometry"] = torch.zeros_like(supervised["geometry"])
                invalid_loss = (~torch.isfinite(loss.detach())).int()
                dist.all_reduce(invalid_loss)
                sync_gradients(m.parameters())
            if getattr(m, "actor_variant", None):
                weights = m.policy_head[0].weight.grad.detach()
                if m.clock_gait is not None:
                    diagnostics["actor_gait_grad"] = weights[:, m.hidden:m.condition_start].norm()
                grad = weights[:, m.condition_start:]
                diagnostics["actor_phase_grad"] = grad[:, 12:20].norm()
                diagnostics["actor_command_grad"] = grad[:, :12].norm()
                if grad.size(1) > 20:
                    diagnostics["actor_extra_grad"] = grad[:, 20:].norm()
            if placement is not None:
                if placement.predict is not None:
                    diagnostics["placement_head_grad"] = placement.predict.weight.grad.detach().norm()
                if placement.adjust is not None:
                    diagnostics["placement_action_grad"] = placement.adjust.grad.detach().norm()
                if getattr(placement, "local", None) is not None:
                    diagnostics["spatial_head_grad"] = placement.local[-1].weight.grad.detach().norm()
            if pff:
                diagnostics["pff_grad"] = m.field.weight.grad.detach().norm()
                m._seq_pff_logits = None
            norms = _clip_groups(groups, cfg.max_grad_norm, supervised=supervised, invalid_loss=invalid_loss)
            for key in head_steps:
                head_steps[key] += int(key in norms)
            rf_grad_norm = norms.get("risk_field")
            if rf_grad_norm is None:
                rf_grad_norm = rec.new_zeros(())
            optimizer.step()
            accepted_samples += ratio.numel()
            accepted_kls.append(kl_value)
            with torch.no_grad():
                clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
                counts.append(ids.numel())
                totals.append(torch.stack((loss, *policy, *value, rec, sym, entropy,
                                           kl, clip_fraction, rf_loss.detach(), rf_brier, rf_grad_norm,
                                           *diagnostics.values())))
        if stop_kl is not None:
            break
    keys = ("loss", "policy_stab", "policy_nav", "value_stab", "value_nav",
            "reconstruction", "symmetry", "entropy", "approx_kl", "clip_fraction",
            "risk_field_loss", "risk_field_brier", "risk_head_grad_norm")
    pooled = torch.stack(totals)
    if parallel:
        pooled, toy_counts, rollout = ppo_parallel.pool(pooled, toy_counts, rollout)
        counts *= dist.get_world_size()
    # Aggregate on device, then transfer one summary including conditional
    # diagnostics. Preserve the environment weights for uneven tensor_split.
    summary = pooled.mean(0)
    conditional = []
    if placement is not None or pff:
        if n % minibatches:
            weights = pooled.new_tensor(counts)
        else:
            weights = pooled.new_full((len(counts),), n // minibatches)
        if placement is not None:
            summary[len(keys):] = (pooled[:, len(keys):] * weights[:, None]).sum(0) / weights.sum()
        if pff:
            j = len(keys) + list(diagnostics).index("pff_valid_fraction")
            valid = pooled[:, j] * weights
            mass = valid.sum()
            summary[j] = mass / weights.sum()
            denominator = mass.masked_fill(mass == 0, 1)
            for i, key in enumerate(diagnostics, len(keys)):
                if key.endswith(("_brier", "_target_mean", "_pred_mean")):
                    conditional.append(key)
                    summary[i] = (pooled[:, i] * valid).sum() / denominator
    if targets is not None:
        if parallel:
            ppo_parallel.count_executions(placement, obs["lock_route"], targets)
        else:
            placement.count_executions(obs["lock_route"], targets)
    for name, count_key in (("leg_event_loss", "leg_loss_count"), ("k_lead_loss", "k_lead_loss_count")):
        if name in diagnostics:
            j = len(keys) + list(diagnostics).index(name)
            mass = pooled[:, len(keys) + list(diagnostics).index(count_key)]
            summary[j] = (pooled[:, j] * mass).sum() / mass.sum().clamp_min(1)
    if toy_counts:
        # Avoid giving minibatches with few or no toy frames equal weight in telemetry.
        counts_toy = torch.stack(toy_counts).to(pooled.dtype)
        weights_toy = counts_toy / counts_toy.sum().clamp_min(1)
        for i, key in enumerate((*keys, *diagnostics)):
            if key in ("risk_field_loss", "risk_field_brier") or (
                key.startswith("placement_") and not key.endswith("_grad")
            ):
                summary[i] = (pooled[:, i] * weights_toy).sum()
    summary = torch.cat((summary, torch.stack(tuple(rollout.values()))))
    metrics = dict(zip((*keys, *diagnostics, *rollout), summary.tolist(), strict=True))
    metrics.update({f"{key}_optimizer_steps": count for key, count in head_steps.items()})
    if k_targets is not None:
        if not metrics.pop("k_lead_loss_count"):
            metrics.pop("k_lead_loss")
        if not metrics["k_lead_valid"]:
            for key in ("k_lead_predicted", "k_lead_brier"):
                metrics.pop(key)
    if "leg_attempts" in metrics:
        if not metrics["leg_attempts"]:
            metrics.pop("leg_accept_rate")
        if placement.local is None:
            # Explicit commands replace the unused clearance classifier.
            for key in list(metrics):
                if key.startswith("placement_") and key != "placement_action_grad":
                    del metrics[key]
    if targets is not None:
        if not metrics.pop("leg_loss_count"):
            metrics.pop("leg_event_loss")
        if not metrics["leg_supervised"]:
            for key in ("leg_positive_rate", "leg_predicted", "leg_event_brier"):
                metrics.pop(key)
    metrics.update(
        optimizer_steps=len(totals), optimizer_steps_planned=cfg.epochs * minibatches,
        epochs=cfg.epochs, minibatches=minibatches, target_kl=cfg.target_kl,
        accepted_samples=accepted_samples, effective_epochs=accepted_samples / logp.numel(),
        first_kl=accepted_kls[0], last_accepted_kl=accepted_kls[-1], kl_stop=stop_kl is not None,
    )
    if stop_kl is not None:
        metrics["stop_kl"] = stop_kl
    if placement is not None:
        # Pool numerators and denominators separately. An abstention must not
        # appear as a zero-error choice, even when a whole batch abstains.
        for key, coverage in (
            ("placement_choice_error_mm", "placement_matched"),
            ("placement_selected_risk", "placement_accept"),
            ("placement_false_safe", "placement_danger_fraction"),
        ):
            if key in metrics and metrics[coverage] > 0:
                metrics[key] /= metrics[coverage]
            else:
                metrics.pop(key, None)
    if pff and not metrics["pff_valid_fraction"]:
        for key in conditional:
            metrics.pop(key)
    return metrics
