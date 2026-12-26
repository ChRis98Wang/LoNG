"""Horizon-split PPO with wired 2D Risk Field auxiliary loss and grad-norm logging."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F

from .model import mirror_action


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


def risk_field_loss(logits, terrain, edge_threshold_m: float = 0.015, *, legacy_pooling=False):
    """Supervise occupied cell centres. Only the actor applies footprint geometry."""
    target = (terrain[..., 0, :27, 5:25] > edge_threshold_m).to(logits.dtype)
    if legacy_pooling:
        # Preserve the old labels and metrics on unversioned checkpoint resumes.
        core = target.reshape(-1, 1, 27, 20)
        ring1 = F.max_pool2d(core, 3, stride=1, padding=1)
        ring2 = F.max_pool2d(ring1, 3, stride=1, padding=1)
        target = torch.maximum(core, torch.maximum(0.55 * ring1, 0.20 * ring2)).reshape_as(target)
    loss = F.binary_cross_entropy_with_logits(logits, target)
    with torch.no_grad():
        brier = (torch.sigmoid(logits) - target).square().mean()
    return loss, brier


@torch.no_grad()
def _exact_kl(old_mean, old_std, out):
    """Mean KL(old || new) of the 12-D diagonal Gaussians before action clamping."""
    std = out.dist.stddev
    log_var_ratio = 2 * (old_std / std).log()
    shift = ((old_mean - out.mean) / std).square()
    return 0.5 * (shift + (log_var_ratio.expm1() - log_var_ratio)).sum(-1).mean()


def update(m, optimizer, obs, state0, actions, logp, values, rewards, next_values,
           terminated, truncated, cfg=PPOConfig(), *, old_mean=None, old_std=None, geometry_weight=1.0):
    """Use whole environments as minibatch units, never shuffled time steps."""
    if cfg.epochs < 1 or cfg.minibatches < 1:
        raise ValueError("epochs and minibatches must be positive")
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
    adv, returns = gae(rewards, values, next_values, terminated, truncated, cfg)
    done = terminated | truncated
    n = actions.size(1)
    groups = {key: [] for key in ("actor", "decoder", "risk_field", "field", "placement", "stability", "navigation")}
    for name, p in m.named_parameters():
        prefix = name.split(".", 1)[0]
        groups[prefix if prefix in groups else "actor"].append(p)

    # Keep rollout telemetry independent of each placement head's accepted-batch metrics.
    rollout = {"raw_action_saturation": (actions.detach().abs() >= 1).float().mean()}
    has_snapshot = old_mean is not None and old_std is not None
    if has_snapshot:
        rollout["policy_std_min"] = old_std.detach().amin()
    if cfg.risk_field > 0 and "hazard" in obs:
        occupied = obs["hazard"][..., 0, :27, 5:25] > cfg.risk_edge_threshold_m
        rollout["hazard_positive_fraction"] = occupied.sum(dtype=torch.float32) / occupied.numel()
        del occupied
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
            a = adv[:, ids]
            if a.size(0) * a.size(1) > 1:
                a = (a - a.mean((0, 1))) / (a.std((0, 1), unbiased=False) + 1e-8)
            new_logp = out.dist.log_prob(actions[:, ids])
            logratio = new_logp - logp[:, ids]
            ratio = logratio.exp()
            k3 = ratio.detach() - 1 - logratio.detach()
            kl = k3.mean()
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
                rollout["stop_kl_top_share"] = mass.amax() / mass.sum()
                # No backward pass will release the saved activations of rejected batches.
                if placement is not None:
                    m._seq_placement = None
                if pff:
                    m._seq_pff_logits = None
                if risk is not None:
                    m._seq_risk_logits = None
                break
            policy = clipped_policy(ratio, a, cfg.clip)
            old, target = values[:, ids], returns[:, ids]
            limited = old + (out.value - old).clamp(-cfg.value_clip, cfg.value_clip)
            value = torch.maximum((out.value - target).square(), (limited - target).square())
            value = 0.5 * value.mean((0, 1))
            rec = terrain_loss(prediction, batch["terrain"])
            sym = F.mse_loss(mirrored, mirror_action(out.mean.detach()))
            entropy = out.dist.entropy().mean()
            risk_logits = getattr(m, "_seq_risk_logits", None)
            if cfg.risk_field > 0.0 and risk_logits is not None:
                rf_loss, rf_brier = risk_field_loss(
                    risk_logits, batch["hazard"], edge_threshold_m=cfg.risk_edge_threshold_m,
                    legacy_pooling=risk.legacy_pooling,
                )
            else:
                rf_loss = rec.new_zeros(())
                rf_brier = rec.new_zeros(())
            loss = (policy.sum() + value.sum() - cfg.entropy * entropy
                    + cfg.reconstruction * rec + cfg.symmetry * sym
                    + geometry_weight * cfg.risk_field * rf_loss)

            if placement is not None:
                aux, diagnostics = placement.auxiliary_loss(m._seq_placement, batch["placement_labels"])
                loss = loss + geometry_weight * cfg.placement_weight * aux
                diagnostics["placement_loss"] = aux.detach()
            if pff:
                from .isaac.pff_labels import field_loss

                aux, diagnostics = field_loss(m._seq_pff_logits, batch["pff_labels"],
                                              batch["pff_valid"][..., 0])
                loss = loss + geometry_weight * cfg.placement_weight * aux
                diagnostics["pff_loss"] = aux.detach()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            risk_grads = [p.grad.detach() for p in groups["risk_field"] if p.grad is not None]
            if risk_grads:
                rf_grad_norm = torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g) for g in risk_grads])
                )
            else:
                rf_grad_norm = rec.new_zeros(())
            if placement is not None:
                diagnostics["placement_head_grad"] = placement.predict.weight.grad.detach().norm()
                diagnostics["placement_action_grad"] = placement.adjust.grad.detach().norm()
            if pff:
                diagnostics["pff_grad"] = m.field.weight.grad.detach().norm()
                m._seq_pff_logits = None
            for params in groups.values():
                if params:
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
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
    summary = torch.cat((pooled.mean(0), torch.stack(tuple(rollout.values()))))
    metrics = dict(zip((*keys, *diagnostics, *rollout), summary.tolist(), strict=True))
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
        weights = pooled.new_tensor(counts)
        means = (pooled[:, len(keys):] * weights[:, None]).sum(0) / weights.sum()
        metrics.update(zip(diagnostics, means.tolist(), strict=True))
        for key, coverage in (
            ("placement_choice_error_mm", "placement_matched"),
            ("placement_selected_risk", "placement_accept"),
            ("placement_false_safe", "placement_danger_fraction"),
        ):
            if key in metrics and metrics[coverage] > 0:
                metrics[key] /= metrics[coverage]
            else:
                metrics.pop(key, None)
    if pff:
        # Report geometry quality on valid toy samples, never on empty-lane placeholders.
        weights = pooled.new_tensor(counts)
        valid = pooled[:, len(keys) + list(diagnostics).index("pff_valid_fraction")] * weights
        metrics["pff_valid_fraction"] = (valid.sum() / weights.sum()).item()
        for i, key in enumerate(diagnostics):
            if key.endswith(("_brier", "_target_mean", "_pred_mean")):
                if metrics["pff_valid_fraction"]:
                    metrics[key] = ((pooled[:, len(keys) + i] * valid).sum() / valid.sum()).item()
                else:
                    metrics.pop(key)
    return metrics
