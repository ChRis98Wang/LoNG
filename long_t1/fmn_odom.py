"""T1 adaptation of Forget-Me-Not's GRU side odometer and LT pose loss.

The encoder reads T1 proprioception, the phase clocks and signed wait time.
The stationary reference is the episode origin. Integration is kept separate
from the hidden state for shadow evaluation. Equations and initialization follow
amazon-far/forget-me-not @ b67573a, stones/fgn.yaml (Apache-2.0).
"""

import torch
from torch import Tensor, nn

SCALE = 0.01


def _packing(reset: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sort independent episodes by length, keeping each mirror pair adjacent.

    One host read per replay. The packed GRU requires CPU batch sizes. Build
    indices with O(T*B) space even when every row resets every tick.
    """
    ticks, batch = reset.shape
    size = ticks * batch
    boundary = reset.detach().to("cpu", copy=True)
    boundary[0] = True
    lane, tick = boundary.t().nonzero(as_tuple=True)
    starts = lane * ticks + tick
    lengths = torch.diff(starts, append=starts.new_tensor([size]))
    lengths, order = lengths.sort(descending=True)
    lane, tick = lane[order], tick[order]
    counts = lengths.bincount(minlength=ticks + 1)[1:]
    sizes = counts.flip(0).cumsum(0).flip(0)[: int(lengths[0])]
    # For each packed row find its step within the episode and its episode.
    elapsed = torch.arange(len(sizes), device="cpu").repeat_interleave(
        sizes, output_size=size
    )
    episode = torch.arange(size, device="cpu") - (sizes.cumsum(0) - sizes)[elapsed]
    rows = (tick[episode] + elapsed) * batch + lane[episode]
    restore = torch.empty_like(rows)
    restore[rows] = torch.arange(size, device="cpu")
    return (
        rows.to(reset.device),
        restore.to(reset.device),
        (lane + (tick > 0).long() * batch).to(reset.device),
        sizes * 2,
    )


class FmnOdomGRU(nn.Module):
    """Mirror-equivariant learned body increments, no analytic residual."""

    input_dim = 47
    # camera_input=false masks the 64 CNN columns. input_terms=[] keeps
    # the complete encoder layout, including the waiting-time feature.
    encoder_input_dim = input_dim + 64
    hidden_dim = 256
    state_width = 2 * hidden_dim + 1
    increment_width = 6

    def __init__(self):
        super().__init__()
        d = self.hidden_dim
        self.odo_encoder = nn.Sequential(
            nn.Linear(self.encoder_input_dim, d), nn.LayerNorm(d, eps=1e-6), nn.ELU()
        )
        self.odo_gru_input = nn.Linear(d, 3 * d)
        self.odo_gru_recurrent = nn.Linear(d, 3 * d, bias=False)
        self.odo_gru_candidate_bias = nn.Parameter(torch.zeros(d))
        self.odo_head = nn.Linear(d, self.increment_width)
        # RecurrentActor initializes linear layers first; the side odometer
        # then overrides GRU weights and the small-gain output projection.
        nn.init.orthogonal_(self.odo_encoder[0].weight, gain=2**0.5)
        nn.init.zeros_(self.odo_encoder[0].bias)
        nn.init.zeros_(self.odo_gru_input.bias)
        std = d**-0.5 / 0.8796256610342398
        nn.init.trunc_normal_(self.odo_gru_input.weight, std=std, a=-2 * std, b=2 * std)
        for gate in self.odo_gru_recurrent.weight.chunk(3, 0):
            nn.init.orthogonal_(gate)
        nn.init.orthogonal_(self.odo_head.weight, gain=0.01)
        nn.init.zeros_(self.odo_head.bias)

        # T1 stones mapping: gyro, gravity, 3 * (q-home), .3 * dq, previous
        # action, sin(L,R), cos(L,R), signed wait. A sagittal reflection
        # swaps left and right clock channels and preserves the wait.
        indices = list(range(self.input_dim))
        signs = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0] + [1.0] * (self.input_dim - 6)
        for offset in (6, 18, 30):
            for leg in range(4):
                first = offset + 3 * leg
                opposite = offset + 3 * (leg ^ 1)
                indices[first : first + 3] = range(opposite, opposite + 3)
                signs[first] = -1.0
        indices[42:46] = [43, 42, 45, 44]
        self.register_buffer("permutation", torch.tensor(indices), persistent=False)
        self.register_buffer("signs", torch.tensor(signs), persistent=False)
        self.register_buffer("bounds", torch.tensor([0.1, 0.1, 0.4]), persistent=False)
        self.register_buffer(
            "reflection", torch.tensor([1.0, -1.0, -1.0]), persistent=False
        )

    def mirror(self, features: Tensor) -> Tensor:
        return features.index_select(-1, self.permutation) * self.signs

    def initial_state(self, batch_size: int) -> Tensor:
        return self.bounds.new_zeros(1, batch_size, self.state_width)

    def _encode(self, features: Tensor) -> Tensor:
        # Preserve FMN's stop_gradient at the boundary with the actor.
        features = features.detach()
        pair = torch.stack((features, self.mirror(features)), dim=1)
        layout = nn.functional.pad(
            pair.flatten(0, 1), (0, self.encoder_input_dim - self.input_dim)
        )
        return self.odo_encoder(layout)

    def _decode(self, hidden: Tensor) -> Tensor:
        raw = self.odo_head(hidden)[..., :3]
        bounded = self.bounds * torch.tanh(SCALE * raw / self.bounds)
        own, reflected = bounded.unflatten(0, (-1, 2)).unbind(1)
        robot = (own + self.reflection * reflected) * 0.5
        # reference_step=none overwrites the last three channels with exact zeros.
        return torch.cat((robot, torch.zeros_like(robot)), -1)

    def _state(self, hidden: Tensor) -> Tensor:
        pair = hidden.reshape(-1, 2 * self.hidden_dim)
        return torch.cat((pair, torch.ones_like(pair[:, :1])), -1).unsqueeze(0)

    def step(self, features: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """Consume [B,47] after clearing reset lanes. First observation primes the GRU."""
        if features.ndim != 2 or features.size(-1) != self.input_dim:
            raise ValueError("expected [B,47] T1 sensor observations")
        hidden = h[0, :, :-1].reshape(-1, self.hidden_dim)
        ir, iz, inc = self.odo_gru_input(self._encode(features)).chunk(3, -1)
        hr, hz, hc = self.odo_gru_recurrent(hidden).chunk(3, -1)
        r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
        candidate = (inc + r * (hc + self.odo_gru_candidate_bias)).tanh()
        hidden = (1 - z) * candidate + z * hidden
        return self._decode(hidden) * h[0, :, -1:], self._state(hidden)

    def _replay(self, x: Tensor, sizes: Tensor, initial: Tensor) -> Tensor:
        """One native packed GRU (cuDNN on supported GPUs), same gates as step()."""
        # PyTorch GRU takes two 3D gate biases. FMN learns only the candidate
        # part of the recurrent bias, inside the reset multiplication.
        bias = self.odo_gru_candidate_bias
        recurrent_bias = torch.cat((bias.new_zeros(2 * self.hidden_dim), bias))
        weights = [
            self.odo_gru_input.weight,
            self.odo_gru_recurrent.weight,
            self.odo_gru_input.bias,
            recurrent_bias,
        ]
        states, _ = torch.ops.aten.gru.data(
            x, sizes, initial, weights, True, 1, 0.0, self.training, False
        )
        return states

    def forward(
        self, features: Tensor, h: Tensor, reset: Tensor
    ) -> tuple[Tensor, Tensor]:
        """[T,B,47] replay, reset[t,b] clears that lane *before* reading t."""
        if (
            features.ndim != 3
            or features.size(-1) != self.input_dim
            or not features.numel()
        ):
            raise ValueError("expected nonempty [T,B,47] T1 sensor observations")
        if reset.shape != features.shape[:2] or reset.dtype != torch.bool:
            raise ValueError("expected a boolean [T,B] reset mask")
        ticks, batch = reset.shape
        if h.shape != (1, batch, self.state_width):
            raise ValueError("expected [1,B,513] initial state")
        rows, restore, sources, sizes = _packing(reset)
        first = h[0, :, :-1].masked_fill(reset[0, :, None], 0.0)
        initial = torch.cat((first, torch.zeros_like(first)), 0).index_select(
            0, sources
        )
        x = self._encode(features.flatten(0, 1).index_select(0, rows))
        states = self._replay(x, sizes, initial.reshape(1, -1, self.hidden_dim))
        last = states.unflatten(0, (-1, 2)).index_select(0, restore[-batch:])
        increments = (
            self._decode(states).index_select(0, restore).reshape(ticks, batch, 6)
        )
        started = (~reset).to(increments.dtype)
        started = torch.cat((started[:1] * h[..., -1], started[1:]), 0)
        return increments * started[..., None], self._state(last)


def _wrap(yaw: Tensor) -> Tensor:
    # FMN uses the half-open interval [-pi, pi). Prefix scans can span
    # several revolutions, so subtract all complete turns in one operation.
    turn = 2 * torch.pi
    return yaw - turn * torch.floor((yaw + torch.pi) / turn)


def se2_compose(a: Tensor, b: Tensor) -> Tensor:
    """Pose a followed by local displacement b, each [..., x,y,yaw]."""
    x, y, yaw = a.unbind(-1)
    dx, dy, delta = b.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack(
        (x + c * dx - s * dy, y + s * dx + c * dy, _wrap(yaw + delta)), -1
    )


def se2_inverse(pose: Tensor) -> Tensor:
    x, y, yaw = pose.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((-c * x - s * y, s * x - c * y, _wrap(-yaw)), -1)


def lt_pose_move(pose: Tensor, steps: Tensor) -> Tensor:
    """Update the reference pose expressed in the robot frame."""
    return se2_compose(se2_inverse(steps[..., :3]), se2_compose(pose, steps[..., 3:]))


def _path(steps: Tensor, start: Tensor) -> Tensor:
    """Segmented SE(2) prefix product. First increment of each segment is zero."""

    def prefix(v):
        total = v.cumsum(0)
        return total - total.gather(0, start)

    dx, dy, da = steps.unbind(-1)
    angle = prefix(da)
    before = angle - da
    c, s = before.cos(), before.sin()
    return torch.stack((prefix(c * dx - s * dy), prefix(s * dx + c * dy), angle), -1)


def fmn_loss(
    increments: Tensor,
    target: Tensor,
    reset: Tensor,
    valid: Tensor | None = None,
    *,
    anchor: Tensor | None = None,
    transition_weight: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """FMN LT-pose objective, with a static reference at the episode origin.

    target[t] is the true robot displacement t-1 -> t in the previous body
    frame. anchor[t] is the true origin in the current body frame [T,B,3].
    Alternatively supply only anchor[0] [B,3] and integrate target to get
    truth. Omit anchor only if every lane starts at home. A valid mask
    excludes missing observations, cutting both adjacent transitions.
    """
    if increments.ndim != 3 or increments.size(-1) != 6 or not increments.numel():
        raise ValueError("expected nonempty [T,B,6] LT increments")
    if reset.shape != increments.shape[:2] or reset.dtype != torch.bool:
        raise ValueError("expected a boolean [T,B] reset mask")
    if target.shape != (*reset.shape, 3):
        raise ValueError("expected [T,B,3] robot displacement labels")
    if valid is None:
        valid = torch.ones_like(reset)
    if valid.shape != reset.shape or valid.dtype != torch.bool:
        raise ValueError("expected a boolean [T,B] valid mask")
    if anchor is not None and anchor.shape not in (target.shape, target.shape[1:]):
        raise ValueError("expected [T,B,3] or [B,3] reference poses")
    # No loss across a reset or BPTT boundary. The t=0 observation still
    # affects future predictions through the GRU, including on carried lanes.
    transition = valid & ~reset
    transition[0] = False
    transition[1:] &= valid[:-1]
    time = torch.arange(len(reset), device=reset.device)[:, None]
    start = time.masked_fill(transition, 0).cummax(0).values
    steps = increments.masked_fill(~transition[..., None], 0.0)
    labels = target.detach().masked_fill(~transition[..., None], 0.0)
    if anchor is not None and anchor.ndim == 3:
        truth = anchor.detach().masked_fill(~valid[..., None], 0.0)
        # Only carried sequences use the true anchor. In an episode
        # starting at this tick the reference pose is initialized to home.
        home = truth.masked_fill(reset[..., None], 0.0)
        seed = home.gather(0, start[..., None].expand_as(home))
    else:
        origin = torch.zeros_like(labels[0]) if anchor is None else anchor.detach()
        seed = origin.expand_as(labels).masked_fill(
            ((start != 0) | reset[0] | ~valid[0])[..., None], 0.0
        )
        truth = se2_compose(se2_inverse(_path(labels, start)), seed)

    robot = _path(steps[..., :3], start)
    reference = _path(steps[..., 3:], start)
    estimate = lt_pose_move(seed, torch.cat((robot, reference), -1))
    xy = (estimate[..., :2] - truth[..., :2]).square().sum(-1)
    a, b = estimate[..., 2], truth[..., 2]
    yaw = (a.cos() - b.cos()).square() + (a.sin() - b.sin()).square()
    total = (xy + yaw).masked_fill(~valid, 0.0).sum() / (4 * valid.sum()).clamp_min(1)
    error = (steps - torch.cat((labels, torch.zeros_like(labels)), -1)) / SCALE
    inc = error.square().sum() / (6 * transition.sum()).clamp_min(1)
    if transition_weight is not None:
        # Distributed ranks have equal observation counts but may have
        # different numbers of labelled transitions after masking resets.
        inc = inc * transition_weight.detach()
    return 10 * total + inc, {"odo_sum": total.detach(), "odo_inc": inc.detach()}
