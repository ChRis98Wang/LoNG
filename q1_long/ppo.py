"""Recurrent horizon-split LoNG PPO for Q1, with separate risk supervision."""

from math import isfinite

import torch
from torch.distributions import Normal
from torch.nn import functional as F

from long_t1.ppo import PPOConfig, clipped_policy, gae, terrain_loss


def update(model, optimizer, batch, config: PPOConfig):
    """Optimize intact per-environment sequences and the two clipped objectives."""
    actions, old_logp = batch["action"], batch["logp"]
    values, rewards = batch["value"], batch["reward"]
    terminated, truncated = batch["terminated"], batch["truncated"]
    if actions.shape != (*terminated.shape, 22) or old_logp.shape != terminated.shape:
        raise ValueError("expected T×B×22 Gaussian actions and T×B episode flags")
    if config.epochs < 1 or config.minibatches < 1:
        raise ValueError("PPO epochs and minibatches must be positive")
    if (model.risk_field is None) != (config.risk_field == 0):
        raise ValueError("risk-field rollout and PPO weight must agree")
    advantage, returns = gae(rewards, values, batch["next_value"], terminated, truncated, config)
    done = terminated | truncated
    groups = {name: [] for name in ("actor", "stability", "navigation", "decoder", "risk_field")}
    for name, param in model.named_parameters():
        family = name.split(".", 1)[0]
        groups[family if family in groups else "actor"].append(param)
    n_envs = actions.shape[1]
    n_minibatches = min(n_envs, config.minibatches)
    accepted = []
    stop_kl = None
    first_exact_kl = None
    for _ in range(config.epochs):
        permutation = torch.randperm(n_envs, device=actions.device)
        for random_ids in permutation.tensor_split(n_minibatches):
            sensors = {key: value[:, random_ids] for key, value in batch["sensors"].items()}
            truth = {key: value[:, random_ids] for key, value in batch["truth"].items()}
            initial = batch["initial_state"][:, random_ids].detach()
            rollout = model.sequence(sensors, truth, initial, done[:, random_ids])
            out = rollout.output
            new_logp = out.dist.log_prob(actions[:, random_ids])
            log_ratio = new_logp - old_logp[:, random_ids]
            ratio = log_ratio.exp()
            approx = (ratio - 1. - log_ratio).mean().detach()
            kl = float(approx)
            if not isfinite(kl):
                raise FloatingPointError("nonfinite PPO ratio")
            if not accepted:
                old_mean = batch["old_mean"][:, random_ids]
                old = Normal(old_mean, batch["old_std"], validate_args=False)
                exact = torch.distributions.kl_divergence(old, out.dist.base_dist).sum(-1).mean()
                first_exact_kl = float(exact.detach())
            if accepted and config.target_kl > 0 and kl > config.target_kl:
                stop_kl = kl
                break

            a = advantage[:, random_ids]
            if a.shape[0] * a.shape[1] > 1:
                a = (a - a.mean((0, 1))) / (a.std((0, 1), unbiased=False) + 1e-8)
            policy = clipped_policy(ratio, a, config.clip)
            value_old, target = values[:, random_ids], returns[:, random_ids]
            value_clip = value_old + (out.value - value_old).clamp(-config.value_clip, config.value_clip)
            value = .5 * torch.maximum((out.value - target).square(), (value_clip - target).square()).mean((0, 1))
            reconstruction = terrain_loss(rollout.reconstruction, truth["terrain"])
            symmetry = F.mse_loss(rollout.mirrored_mean, model.mirror_action(out.mean.detach()))
            entropy = out.dist.entropy().mean()
            if rollout.risk_logits is not None:
                hazard = batch["hazard"][:, random_ids]
                risk = F.binary_cross_entropy_with_logits(rollout.risk_logits, hazard)
                brier = (rollout.risk_logits.detach().sigmoid() - hazard).square().mean()
            else:
                risk = entropy.new_zeros(())
                brier = entropy.new_zeros(())
            loss = (policy.sum() + value.sum() - config.entropy * entropy
                    + config.reconstruction * reconstruction + config.symmetry * symmetry
                    + config.risk_field * risk)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            risk_grad = entropy.new_zeros(())
            for name, parameters in groups.items():
                if parameters:
                    norm = torch.nn.utils.clip_grad_norm_(
                        parameters, config.max_grad_norm, error_if_nonfinite=True,
                    )
                    if name == "risk_field":
                        risk_grad = norm
            optimizer.step()
            clip_fraction = ((ratio.detach() - 1.).abs() > config.clip).float().mean()
            result = (loss, *policy, *value, entropy, reconstruction, symmetry, risk,
                      brier, risk_grad, approx, clip_fraction)
            accepted.append([float(x.detach()) for x in result])
        if stop_kl is not None:
            break
    keys = ("loss", "policy_stab", "policy_nav", "value_stab", "value_nav", "entropy",
            "reconstruction", "symmetry", "risk_loss", "risk_brier", "risk_grad_norm",
            "approx_kl", "clip_fraction")
    stats = dict(zip(keys, torch.tensor(accepted, dtype=torch.float64).mean(0).tolist()))
    hazard = batch["hazard"]
    stats.update(
        optimizer_steps=len(accepted), optimizer_steps_planned=config.epochs * n_minibatches,
        first_exact_kl=first_exact_kl, stop_kl=stop_kl, kl_stop=stop_kl is not None,
        raw_action_saturation=float((actions.abs() > 1.).float().mean()),
        hazard_positive_fraction=float((hazard >= .5).float().mean()) if hazard is not None else None,
        hazard_mean_target=float(hazard.mean()) if hazard is not None else None,
    )
    return stats
