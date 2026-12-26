"""Trainable T1 PFF actor. No teacher, map labels or ground-truth motion in actor inputs.

The 200 slots form one physical bank. Protect the most recent 64 exposures
and evict by decayed attention from the rest. During PPO replay, use the two
slot decisions made by the behaviour policy for each environment and tick.
All continuous feature, pose and attention paths are recomputed.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import LoNG, head, mirror_obs, unroll
from .placement import SPAN, Lattice

HIDDEN, WIDTH, HEADS, READ = 448, 128, 4, 64
SLOTS, RECENT = 200, 64
# Two layer inputs, relative (x,y,yaw), age (0 means empty) and cumulative score.
ROW = 2 * WIDTH + 5
BANK = ROW * SLOTS + READ
BANK_ROWS = math.ceil(BANK / HIDDEN)
DECAY = 0.5 ** (1 / 256)


def _local_pose(tags, xy, yaw):
    """Re-express pose tags in each query's horizontal frame."""
    c, s = yaw.cos(), yaw.sin()
    dx, dy = (tags[:, None, :, :2] - xy[:, :, None]).unbind(-1)
    return torch.stack((c * dx + s * dy, c * dy - s * dx, tags[:, None, :, 2] - yaw), -1)


class PoseAttention(nn.Module):
    """4-head TXL block with a relative pose bias on both scores and values."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key_value = nn.Linear(WIDTH, 2 * WIDTH)
        self.pose_query = nn.Linear(WIDTH // HEADS, 24)
        self.pose_read = nn.Linear(HEADS * 24, WIDTH, bias=False)
        self.age_rate = nn.Parameter(torch.full((HEADS, 1, 1), -3.0))
        self.output = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, WIDTH)
        )

    def forward(self, x, cache, pose, age_bias, valid):
        # cache [B,M,D], current segment [B,T,D]. Never project an M-slot
        # tensor T times. For each query, exactly its live slots + self are visible.
        all_tokens = self.norm(torch.cat((cache, x), 1))
        q = self.query(all_tokens[:, SLOTS:]).unflatten(-1, (HEADS, -1))
        k, v = self.key_value(all_tokens).unflatten(-1, (2, HEADS, -1)).unbind(2)
        scores = q.transpose(1, 2) @ k.permute(0, 2, 3, 1)
        bias = (self.pose_query(q) @ pose.transpose(-1, -2)).transpose(1, 2)
        scores = (scores + bias) * (WIDTH // HEADS) ** -0.5
        scores = scores - F.softplus(self.age_rate) * age_bias[:, None]
        p = scores.masked_fill(~valid[:, None], -1.0e9).softmax(-1)
        context = (p @ v.transpose(1, 2)).transpose(1, 2).flatten(2)
        tagged = (p.transpose(1, 2) @ pose).flatten(2)
        x = x + self.output(context) + self.pose_read(tagged)
        return x + self.ff(x), p.detach().mean(1)


class PoseBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(HIDDEN // 2 + 62, WIDTH)
        self.blocks = nn.ModuleList([PoseAttention(), PoseAttention()])
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, READ))
        rates = math.tau / torch.tensor([0.5, 2.0, 8.0, 32.0, 128.0])
        self.register_buffer("rates", rates, persistent=False)
        self.register_buffer("slots", torch.arange(SLOTS), persistent=False)
        self.register_buffer("write_tag", torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]), persistent=False)

    def _attention(self, x, rows, pose, ages, valid):
        xy, yaw = pose[..., :2], pose[..., 2:]
        radial = (xy.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        xy_scaled = xy * (torch.log1p(radial * 0.5) / radial)
        waves = (xy[..., None] * self.rates).flatten(-2)
        phi = torch.cat((yaw.cos(), yaw.sin(), xy_scaled, waves.sin(), waves.cos()), -1)
        age_bias = ages.clamp_min(0).log1p()
        tokens = self.embed(x)
        hidden, score = self.blocks[0](tokens, rows[..., :WIDTH], phi, age_bias, valid)
        out, _ = self.blocks[1](hidden, rows[..., WIDTH : 2 * WIDTH], phi, age_bias, valid)
        return self.readout(out), torch.cat((tokens, hidden), -1), score

    def step(self, x, state, step, fresh, route=None):
        """One 50 Hz step. Odometry [dx,dy,dyaw] uses the previous yaw frame."""
        rows = state[:, : SLOTS * ROW].reshape(-1, SLOTS, ROW)
        pose = _local_pose(rows[..., -5:-2], step[:, None, :2], step[:, None, 2:3])
        ages = rows[..., -2]
        # Append self, the sole visible key on an empty bank.
        age = F.pad(ages[:, None], (0, 1))
        valid = F.pad((ages > 0)[:, None], (0, 1), value=True)
        read, written, attention = self._attention(x[:, None], rows, F.pad(pose, (0, 0, 0, 1)), age, valid)
        score = rows[..., -1] * DECAY + attention[:, 0, :SLOTS]
        if route is None:
            # Ages 1...63 plus the incoming token must survive. Free slots first.
            priority = score.masked_fill(ages < RECENT, 1e9).masked_fill(ages == 0, -1.0)
            route = priority.argmin(-1).masked_fill(~fresh, -1)
        replace = (self.slots == route[:, None])[..., None]
        next_pose = pose[:, 0].masked_fill((ages == 0)[..., None], 0)
        meta = torch.cat(
            (
                next_pose,
                (ages + (fresh[:, None] & (ages > 0)))[..., None],
                torch.where(fresh[:, None], score, rows[..., -1])[..., None],
            ),
            -1,
        )
        new_meta = self.write_tag.expand_as(meta[:, :1])
        next_rows = torch.where(
            replace, torch.cat((written, new_meta), -1), torch.cat((rows[..., :-5], meta), -1)
        )
        read = torch.where(fresh[:, None], read[:, 0], state[:, -READ:])
        return read, torch.cat((next_rows.flatten(1), read), -1), route

    def replay(self, x, state, step, fresh, done, routes):
        """Vectorized PPO replay, batch-major [B,T,...]. No O(T*M*D) saved token copies."""
        b, t = fresh.shape
        rows = state[:, : SLOTS * ROW].reshape(b, SLOTS, ROW)
        # Reconstruct the identity of every live slot. Tokens are addressed
        # as 0:M (rollout-start cache), M:M+T (new layer inputs).
        ticks = torch.arange(t, device=x.device)
        writes = (self.slots == routes[..., None]) * (SLOTS + ticks[:, None])
        owners = torch.cat((self.slots.expand(b, 1, -1), writes), 1).cummax(1).values
        visible = torch.zeros(b, t, SLOTS + t, device=x.device, dtype=torch.bool)
        visible.scatter_(2, owners[:, :-1], True)
        valid = torch.cat((rows[..., -2] > 0, fresh), dim=1)
        # The self key on a stale tick is harmless (its output is held). Keep
        # it visible even on an empty cache to avoid an all-masked softmax.
        visible &= valid[:, None]
        visible[:, :, SLOTS:] |= torch.eye(t, device=x.device, dtype=torch.bool)
        episodes = F.pad(done.long().cumsum(1), (1, 0))
        source_episode = F.pad(episodes[:, :-1], (SLOTS, 0))
        visible &= episodes[:, :-1, None] == source_episode[:, None]
        frames = F.pad(fresh.to(x.dtype).cumsum(1), (1, 0))
        birth = torch.cat((-rows[..., -2], frames[:, :-1]), dim=1)
        ages = frames[:, :-1, None] - birth[:, None]

        # Relative SE(2) transforms. Segment coordinates are arbitrary across
        # episode boundaries because the causal mask forbids all such reads.
        yaw = step[..., 2:].cumsum(1)
        prev = F.pad(yaw[:, :-1], (0, 0, 1, 0))
        c, s = prev.cos(), prev.sin()
        dx, dy = step[..., :1], step[..., 1:2]
        xy = torch.cat((c * dx - s * dy, s * dx + c * dy), -1).cumsum(1)
        tags = torch.cat((rows[..., -5:-2], torch.cat((xy, yaw), -1)), dim=1)
        pose = _local_pose(tags, xy, yaw)
        read, written, attn = self._attention(x, rows, pose, ages, visible)

        # Stale ticks hold the latest valid read, reset rows never inherit it.
        reset = F.pad(done[:, :-1], (1, 0))
        last = ((fresh | reset) * (ticks + 1)).cummax(1).values
        held = torch.cat((state[:, None, -READ:], read * fresh[..., None]), 1)
        read = held.gather(1, last[..., None].expand(-1, -1, READ))

        # Next state matches single-step collection, including accumulated
        # attention credit. Recurrent gradients stop at the rollout boundary.
        with torch.no_grad():
            end = owners[:, -1]
            keep = (valid & (episodes[:, -1:] == source_episode)).gather(1, end)
            age = frames[:, -1:] - birth
            factor = DECAY ** (frames[:, -1:] - frames[:, 1:])
            weights = factor * fresh.to(x.dtype)
            credit = (attn * (ages > 0) * weights[..., None]).sum(1)
            credit[:, :SLOTS] += rows[..., -1] * DECAY ** frames[:, -1:]
            full = torch.cat(
                (torch.cat((rows[..., :-5], written), 1), pose[:, -1], age[..., None], credit[..., None]),
                -1,
            )
            end_rows = full.gather(1, end[..., None].expand(-1, -1, ROW)).masked_fill(~keep[..., None], 0.0)
            end_read = read[:, -1].masked_fill(done[:, -1:], 0)
        return read, torch.cat((end_rows.flatten(1), end_read), -1)


def _mirror(obs):
    result = mirror_obs(obs)
    step = obs["estimated_step"]
    result["estimated_step"] = torch.cat((step[..., :1], -step[..., 1:]), -1)
    return result


def _bank(rows):
    return rows.transpose(0, 1).flatten(1)[:, :BANK]


def _pack(bank):
    flat = F.pad(bank, (0, BANK_ROWS * HIDDEN - BANK))
    return flat.reshape(-1, BANK_ROWS, HIDDEN).transpose(0, 1)


class PFF(LoNG):
    """LoNG critics plus a compact, recurrent FMN-style foothold actor.

    The first eight rows are ordinary LoNG SRU/critic state. Two additional
    padded banks carry the policy and mirrored history through the collector.
    Evaluation uses this same packed state, ONNX needs just the actor bank.
    """

    def __init__(self, initial_std=0.35):
        super().__init__(hidden=HIDDEN, initial_std=initial_std)
        self.memory = PoseBank()
        self.fuse = nn.Linear(READ, HIDDEN // 2, bias=False)
        self.field = nn.Linear(HIDDEN, 250)
        # Empty curricula have no valid geometry labels. Keep all candidates
        # at p=0.5 (zero command confidence) until supervised learning begins.
        # A loaded checkpoint restores its original weights without any gate.
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)
        self.grid = Lattice()
        self.policy_head = head([HIDDEN + 12, HIDDEN, HIDDEN // 2, HIDDEN // 4, 12])
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.02)
        nn.init.zeros_(self.policy_head[-1].bias)
        self._pff_routes = None
        self._seq_pff_logits = None

    def initial_state(self, num_envs):
        return self.log_std.new_zeros((8 + 2 * BANK_ROWS, num_envs, HIDDEN))

    def select(self, logits):
        land, swing, roll = logits.detach().sigmoid().split((100, 100, 50), -1)
        all_feet = torch.maximum(land, swing).unflatten(-1, (4, 25))
        back = torch.maximum(all_feet[..., 2:, :], roll.unflatten(-1, (2, 25)))
        risk = torch.cat((all_feet[..., :2, :], back), -2)
        cost = (risk + 0.08 * self.grid.cost).masked_fill(risk >= 0.35, 2.0)
        index = cost.argmin(-1)
        chosen = risk.gather(-1, index[..., None]).squeeze(-1)
        confidence = ((0.35 - chosen) / 0.25).clamp(0, 1)
        return self.grid.offsets[index], confidence, index

    def _actions(self, y):
        logits = self.field(y)
        xy, confidence, _ = self.select(logits)
        weight = confidence[..., None]
        command = torch.cat((xy * weight / SPAN, weight), -1).flatten(-2)
        return self.policy_head(torch.cat((y, command), -1)), logits

    def _inputs(self, obs):
        vision, mid = self.encoder(obs["grid"])
        features = torch.cat((obs["proprio"], obs["goal"], obs["phase"], obs["timing"]), -1)
        return vision, mid, features

    def step_actor(self, obs, sru, bank):
        """Real-time actor path, consuming only sensor-derived observations."""
        vision, _, features = self._inputs(obs)
        read, bank, slot = self.memory.step(
            torch.cat((features, vision), -1), bank, obs["estimated_step"], obs["timing"][:, 1] > 0.5
        )
        y, recurrent = self.cell(torch.cat((features, vision + self.fuse(read)), -1), (sru[0], sru[1]))
        action, logits = self._actions(y)
        return action, torch.stack(recurrent), bank, logits, slot

    def act(self, obs, state, *, placement_trace=None):
        mean, sru, bank, logits, _ = self.step_actor(obs, state[:2], _bank(state[8 : 8 + BANK_ROWS]))
        if placement_trace is not None:
            placement_trace.propose(self, obs, logits)
        return mean, torch.cat((sru, state[2:8], _pack(bank), state[8 + BANK_ROWS :]))

    def forward(self, obs, state, *, placement_trace=None):
        # Both actor histories have the same sensor timing, but independent
        # scores, slot decisions and relative poses.
        mirror = _mirror(obs)
        paired = {k: torch.cat((obs[k], mirror[k]), 0) for k in mirror}
        sru = torch.cat((state[:2], state[2:4]), 1)
        banks = torch.cat((_bank(state[8 : 8 + BANK_ROWS]), _bank(state[8 + BANK_ROWS :])), 0)
        actions, sru, banks, logits, slots = self.step_actor(paired, sru, banks)
        self._pff_routes = torch.stack(slots.chunk(2), -1)
        if placement_trace is not None:
            placement_trace.propose(self, obs, logits.chunk(2)[0])
        done = state.new_zeros((1, state.size(1)), dtype=torch.bool)
        values, critics = self._critics(obs, state[:8], done)
        policy, reflected = banks.chunk(2)
        updated = torch.cat((*sru.chunk(2, dim=1), critics, _pack(policy), _pack(reflected)))
        return self._output(actions.chunk(2)[0], values[0], updated)

    def values(self, obs, state):
        return super().values(obs, state[:8])

    def _segment(self, obs, recurrent, bank, done, routes):
        vision, mid, features = self._inputs(obs)
        steps = obs["estimated_step"].unflatten(0, done.shape)
        fresh = obs["timing"][:, 1].unflatten(0, done.shape) > 0.5
        tokens = torch.cat((features, vision), -1).unflatten(0, done.shape)
        if routes is None:
            # Small untraced rollouts or validation. PPO supplies recorded routes.
            reads = []
            for x, motion, is_new, ended in zip(tokens, steps, fresh, done, strict=True):
                read, bank, _ = self.memory.step(x, bank, motion, is_new)
                reads.append(read)
                bank = bank.masked_fill(ended[:, None], 0)
            read = torch.stack(reads)
        else:
            read, bank = self.memory.replay(
                tokens.transpose(0, 1), bank, steps.transpose(0, 1), fresh.T, done.T, routes.T
            )
            read = read.transpose(0, 1)
        fused = vision + self.fuse(read.flatten(0, 1))
        x = torch.cat((features, fused), -1).unflatten(0, done.shape)
        y, recurrent = unroll(self.cell, x, recurrent, done)
        action, logits = self._actions(y)
        return action, recurrent, bank, y, mid, logits

    def sequence(self, obs, state, done):
        routes = obs.get("pff_routes")
        flat = {k: v.flatten(0, 1) for k, v in obs.items()}
        actions, sru, bank, y, mid, logits = self._segment(
            flat,
            state[:2],
            _bank(state[8 : 8 + BANK_ROWS]),
            done,
            None if routes is None else routes[..., 0],
        )
        mirrored, mirror_sru, mirror_bank, _, _, _ = self._segment(
            _mirror(flat),
            state[2:4],
            _bank(state[8 + BANK_ROWS :]),
            done,
            None if routes is None else routes[..., 1],
        )
        self._seq_pff_logits = logits
        values, critics = self._critics(flat, state[:8], done)
        updated = torch.cat((sru, mirror_sru, critics, _pack(bank), _pack(mirror_bank)))
        return self._output(actions, values, updated), self.decoder(y, mid), mirrored
