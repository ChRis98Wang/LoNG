"""One process per simulator. Synchronize learning, never individual control steps."""

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

_host_group = None


def active():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def rank():
    return dist.get_rank() if active() else 0


def world_size():
    return dist.get_world_size() if active() else 1


@contextmanager
def workers(device):
    """Bind the simulator and all collectives to torchrun's local GPU."""
    global _host_group
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        yield device
        return
    cuda = torch.device(device).type == "cuda"
    if cuda:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    dist.init_process_group("nccl" if cuda else "gloo")
    try:
        if cuda:
            _host_group = dist.new_group(backend="gloo")
        yield device
        dist.barrier()
    finally:
        _host_group = None
        dist.destroy_process_group()


@torch.no_grad()
def sync_module(module):
    if active() and module is not None:
        for tensor in module.state_dict().values():
            if isinstance(tensor, torch.Tensor) and tensor.numel():
                dist.broadcast(tensor, src=0)


@torch.no_grad()
def sync_gradients(parameters):
    """Mean dense gradients before clipping. Adam skips globally unused weights."""
    if not active():
        return
    params = [p for p in parameters if p.requires_grad]
    if not params:
        return
    flags = [p.grad is not None for p in params]
    chunks = [
        p.grad.reshape(-1) if used else torch.zeros_like(p).reshape(-1)
        for p, used in zip(params, flags)
    ]
    buf = torch.cat([*chunks, params[0].new_tensor(flags)])
    dist.all_reduce(buf)
    seen = flags if all(flags) else buf[-len(params) :].bool().tolist()
    grads = buf[: -len(params)].div_(world_size()).split([p.numel() for p in params])
    for p, grad, used in zip(params, grads, seen):
        if used:
            p.grad = grad.view_as(p).to(dtype=p.dtype)


def gather_episodes(records, local_n, device):
    """Collect CPU episode snapshots once per rollout, including empty shards."""
    if not active():
        return records
    shards = [None] * world_size() if rank() == 0 else None
    dist.gather_object(records, shards, dst=0, group=_host_group)
    result = []
    for worker, rows in enumerate(shards or []):
        for row in rows:
            row["rank"] = worker
            if "env" in row:
                row["local_env"] = row["env"]
                row["env"] += worker * local_n
            result.append(row)
    return result


def broadcast_state(values):
    if not active():
        return values
    data = [values]
    dist.broadcast_object_list(data, src=0, group=_host_group)
    return data[0]


def validate_workers(options):
    """Refuse inconsistent torchrun commands before entering a collective loop."""
    if active():
        peers = [None] * world_size()
        dist.all_gather_object(peers, options, group=_host_group)
        if any(other != options for other in peers):
            raise ValueError("All ranks must use identical Precision arguments")


def global_levels(levels):
    if not active():
        return levels
    result = levels.new_empty(world_size() * levels.numel())
    dist.all_gather_into_tensor(result, levels.flatten().contiguous())
    return result


def rollout_summary(summary, keys):
    if not active():
        return summary
    if "precision_toy_frames" not in keys:
        dist.all_reduce(summary)
        return summary / world_size()
    # Rear/front evidence is a fraction of toy frames, not of all lanes.
    first = keys.index("front_evidence_fraction")
    if "candidate_overlap_fraction" in keys:
        first = keys.index("candidate_overlap_fraction")
    assert keys[-1] == "precision_toy_frames"
    summary[first:-1].mul_(summary[-1].clone())
    dist.all_reduce(summary)
    summary[:first].div_(world_size())
    summary[first:-1].div_(summary[-1].clamp_min(1))
    return summary


def record_mixed(task, records):
    """Call once on rank zero. Surviving lanes keep their old tier until reset."""
    for row in records:
        if row["scene"] == task.curriculum.scene_name:
            task.record(
                row["scene"],
                row["reason"] == "success",
                row["settled"],
                row.get("precision_qualified", row["light_touch_ok"]),
            )


def finish_iteration(passed, park, curriculum):
    if not active():
        return passed
    passed, phase, level = broadcast_state(
        (passed, park.phase if park is not None else None, curriculum.level)
    )
    if park is not None:
        park.phase = phase
    curriculum.level = level
    return passed
