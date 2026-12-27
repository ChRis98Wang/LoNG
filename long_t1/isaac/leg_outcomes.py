"""On-policy contact targets for executed leg decisions. Never an observation."""

import torch


@torch.no_grad()
def label_outcomes(routes, initial_active, events, done):
    """Label the onset of a frozen route with 1 (contact), 0 (clean), or -1.

    `routes` is [time, env, leg, 5] in pre-action order. `events` stores
    [first unload, first impact, confirmed landing, whole-leg hit] AFTER
    that action. `done` ends a lane *after* its terminal forces. All scans
    are over time only. Each leg has its own independent physical window.

    A positive can be observed even when a collision cuts a swing short.
    A negative needs a release, an impact and a confirmed touchdown within
    this rollout. Neither targets nor simulator events enter the controller.
    """
    if routes.ndim != 4 or routes.shape[-2:] != (4, 5):
        raise ValueError("Expected frozen routes [T,B,4,5]")
    steps, batch = routes.shape[:2]
    if (
        initial_active.shape != (batch, 4)
        or events.shape != (steps, batch, 4, 4)
        or done.shape != (steps, batch)
    ):
        raise ValueError(
            "Leg events, initial lock state and end flags must match routes"
        )
    active = routes[..., 0] > 0
    if not steps:
        return active.float()
    index, confidence = routes[..., 1], routes[..., 2]
    first, impact, landed, hit = events.unbind(-1)
    previous = torch.cat((initial_active[None], active[:-1] & ~done[:-1, :, None]))
    accepted = active & ~previous & (confidence > 0) & (index >= 0) & (index < 25)

    # Segment reductions over the rollout, with no per-step device readbacks
    # and no [time,time,...] pair matrix. The two missing-event sentinels are
    # strictly outside [0, steps). Do not use the future sentinel as an index.
    t = torch.arange(steps, device=routes.device)[:, None, None]

    def latest(mask):
        return torch.where(mask, t, -1).cummax(0).values

    def before(mask):
        last = latest(mask)
        return torch.cat((torch.full_like(last[:1], -1), last[:-1]))

    def upcoming(mask):
        return torch.where(mask, t, steps).flip(0).cummin(0).values.flip(0)

    boundary = landed | done[..., None]
    start = before(boundary)
    end = upcoming(boundary).clamp_max(steps - 1)
    release = latest(first)
    contact = latest(impact)
    previous_active = before(active)
    off = upcoming(~active)
    collision = upcoming(hit)

    # The final unload before landing supersedes any one-tick false release.
    # A pre-armed lock must still be active at that release. A deferred lock
    # must be the first attempt in flight, including previous refusals. Once
    # impact has begun a different lock cannot claim the same swing.
    lift = release.gather(0, end)
    eligible = accepted & (contact <= start) & ~landed
    owns = (lift > start) & (previous_active < lift) & (off > lift)
    touchdown = contact.gather(0, end)
    clean_observable = (
        owns & landed.gather(0, end) & (touchdown > lift) & (touchdown < end)
    )

    # Keep hits during an accepted pre-arm too, even if the link strike ends
    # the episode before liftoff. An unpaired lock cannot claim a later hit
    # after its own expiry. A paired swing includes the confirmation tick.
    unclaimed = (release <= start) | (previous_active < release)
    positive = (collision <= end) & (owns | (unclaimed & (collision < off)))
    valid = eligible & (positive | clean_observable)
    return torch.where(valid, positive.float(), -1.0)
