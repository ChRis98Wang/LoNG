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

    def __post_init__(self):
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
def _clip_groups(groups, max_norm):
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
    if norms and not torch.isfinite(torch.stack(tuple(norms.values()))).all().item():
        raise RuntimeError("The total gradient norm of a PPO parameter group is non-finite")
    for key, norm in norms.items():
        clip_grads(groups[key], max_norm, norm)
    return norms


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
    adv, returns = gae(rewards, values, next_values, terminated, truncated, cfg)
    done = terminated | truncated
    n = actions.size(1)
    groups = {key: [] for key in ("actor", "decoder", "risk_field", "stability", "navigation")}
    for name, p in m.named_parameters():
        prefix = name.split(".", 1)[0]
        groups[prefix if prefix in groups else "actor"].append(p)

    # Diagnostics never participate in the loss, rejection test or optimizer.
    diagnostics = {"raw_action_saturation": (actions.detach().abs() >= 1).float().mean()}
    has_snapshot = old_mean is not None and old_std is not None
    if has_snapshot:
        diagnostics["policy_std_min"] = old_std.detach().amin()
    if cfg.risk_field > 0 and "hazard" in obs:
        # One raw occupancy fraction per rollout, before any legacy pooling.
        occupied = obs["hazard"][..., 0, :27, 5:25] > cfg.risk_edge_threshold_m
        diagnostics["hazard_positive_fraction"] = occupied.sum(dtype=torch.float32) / occupied.numel()
        del occupied
    totals = []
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
            # Reuse one host read for the existing finite check, early stop and diagnostics.
            kl_value = kl.item()
            if not isfinite(kl_value):
                raise FloatingPointError("non-finite PPO ratio")
            reject = bool(totals) and cfg.target_kl > 0 and kl_value > cfg.target_kl
            if has_snapshot and (not totals or reject):
                key = "stop_exact_kl" if reject else "first_exact_kl"
                diagnostics[key] = _exact_kl(old_mean[:, ids], old_std, out)
            if reject:
                stop_kl = kl_value
                # Fraction of the rejected k3 mass due to one time/environment sample.
                mass = k3.clamp_min(0)
                diagnostics["stop_kl_top_share"] = mass.amax() / mass.sum()
                # No backward will free this rejected minibatch's saved activations.
                if risk is not None:
                    m._seq_risk_logits = None
                break
            a = adv[:, ids]
            if a.size(0) * a.size(1) > 1:
                a = (a - a.mean((0, 1))) / (a.std((0, 1), unbiased=False) + 1e-8)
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

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norms = _clip_groups(groups, cfg.max_grad_norm)
            rf_grad_norm = norms.get("risk_field")
            if rf_grad_norm is None:
                rf_grad_norm = rec.new_zeros(())
            optimizer.step()
            accepted_samples += ratio.numel()  # Includes repeats and uneven environment splits.
            accepted_kls.append(kl_value)
            with torch.no_grad():
                clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
                totals.append(torch.stack((loss, *policy, *value, rec, sym, entropy,
                                           kl, clip_fraction, rf_loss.detach(), rf_brier, rf_grad_norm)))
        if stop_kl is not None:
            break
    keys = ("loss", "policy_stab", "policy_nav", "value_stab", "value_nav",
            "reconstruction", "symmetry", "entropy", "approx_kl", "clip_fraction",
            "risk_field_loss", "risk_field_brier", "risk_head_grad_norm")
    summary = torch.cat((torch.stack(totals).mean(0), torch.stack(tuple(diagnostics.values()))))
    stats = dict(zip((*keys, *diagnostics), summary.tolist()))
    stats.update(
        optimizer_steps=len(totals), optimizer_steps_planned=cfg.epochs * minibatches,
        epochs=cfg.epochs, minibatches=minibatches, target_kl=cfg.target_kl,
        accepted_samples=accepted_samples, effective_epochs=accepted_samples / logp.numel(),
        first_kl=accepted_kls[0], last_accepted_kl=accepted_kls[-1], kl_stop=stop_kl is not None,
    )
    if stop_kl is not None:
        stats["stop_kl"] = stop_kl
    return stats
