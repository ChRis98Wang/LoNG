"""Small collectives for synchronous PPO with equal local rollout shapes.

Keep trajectory tensors local. Exchange batch moments and sparse sample counts
before the common KL decision, then pool diagnostics once per rollout.
"""

import torch
import torch.distributed as dist


def _gather(x):
    flat = x.contiguous().view(-1)
    gathered = flat.new_empty(dist.get_world_size() * flat.numel())
    dist.all_gather_into_tensor(gathered, flat)
    return gathered.view(dist.get_world_size(), *x.shape)


@torch.no_grad()
def minibatch(kl, advantage, mask, event, lead):
    """Return common KL, normalized local advantage and per-head DDP weights."""
    variance, mean = torch.var_mean(advantage, dim=(0, 1), unbiased=False)
    frames = kl.new_full((), advantage.size(0) * advantage.size(1)) if mask is None else mask.sum()
    events = kl.new_zeros(()) if event is None else (event >= 0).sum()
    leads = kl.new_zeros(()) if lead is None else (lead >= 0).sum()
    counts = torch.stack((frames, events, leads)).float()
    stats = _gather(torch.cat((kl.view(1), mean, variance, counts)))
    # Combine centered moments, avoiding cancellation for near-constant returns.
    center = stats[:, 1:3].mean(0)
    var = (stats[:, 3:5] + (stats[:, 1:3] - center).square()).mean(0)
    normalized = (advantage - center) / (var.sqrt() + 1e-8)
    # Gradient synchronization averages ranks. Undo that average for masked
    # means to give every valid example the same weight, including empty ranks.
    total = stats[:, 5:].sum(0)
    scales = counts * dist.get_world_size() / total.clamp_min(1)
    return stats[:, 0].mean(), normalized, scales, total > 0


@torch.no_grad()
def pool(pooled, toy_counts, rollout):
    """Keep rank-local minibatch rows for the usual count-weighted reductions."""
    data = torch.stack(tuple(rollout.values()))
    values = [pooled.flatten(), data]
    if toy_counts:
        values.append(torch.stack(toy_counts).to(pooled.dtype))
    gathered = _gather(torch.cat(values))
    batches, metrics, *counts = gathered.split([v.numel() for v in values], dim=1)
    stats = dict(zip(rollout, metrics.unbind(1), strict=True))
    result = {k: v.mean() for k, v in stats.items()}
    if "policy_std_min" in stats:
        result["policy_std_min"] = stats["policy_std_min"].amin()
    if "stop_kl_mass" in stats:
        result["stop_kl_top_share"] = stats["stop_kl_max"].amax() / stats["stop_kl_mass"].sum()
        del result["stop_kl_mass"], result["stop_kl_max"]
    for key in ("leg_attempts", "leg_accepted", "leg_supervised", "leg_positive",
                "k_lead_valid", "k_lead_positive"):
        if key in stats:
            result[key] = stats[key].sum()
    for weight, names in (
        ("leg_attempts", ("leg_accept_rate",)),
        ("leg_supervised", ("leg_positive_rate", "leg_predicted", "leg_event_brier")),
        ("k_lead_valid", ("k_lead_predicted", "k_lead_brier")),
        ("geometry_sample_fraction", ("candidate_known_fraction", "rear_candidate_known_fraction",
                                      "hazard_positive_fraction")),
    ):
        if weight in stats:
            mass = stats[weight]
            weights = mass / mass.sum().clamp_min(1e-12)
            for key in names:
                if key in stats:
                    result[key] = (stats[key] * weights).sum()
    toys = list(counts[0].flatten().unbind()) if counts else []
    return batches.reshape(-1, pooled.size(1)), toys, result


@torch.no_grad()
def count_executions(placement, routes, targets):
    """Only sum this rollout's new observations, never prior checkpoint counts."""
    previous = placement.support.clone()
    placement.count_executions(routes, targets)
    delta = placement.support - previous
    dist.all_reduce(delta)
    placement.support.copy_(previous + delta)
