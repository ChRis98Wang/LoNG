"""Vision-space sole support, Q1 reach constraints, and local support-path selection."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import Legs, level_rotation, sole_quadrature, yaw_rotation
from .sensors import HEIGHT_CENTER, LOCAL_ORIGIN, LOCAL_STEP, PLAN_SHAPE, PLAN_STEP

SOLE_MARGIN = 0.009
TOE_XYZ = (0.12, 0., -.035)
TOE_RADIUS = .002


class Plan(NamedTuple):
    target: torch.Tensor       # [B,2,3] sole center in current heading coordinates
    yaw: torch.Tensor          # [B,2] desired sole yaw relative to heading
    joints: torch.Tensor       # [B,2,6] corresponding bounded leg IK
    valid: torch.Tensor        # [B,2] fully observed, coplanar, reachable candidate
    risk: torch.Tensor         # [B,2,3] sole-area weighted occupancy/gradients
    path: torch.Tensor         # [B,3,2] current and next two support midpoints
    first: torch.Tensor        # [B] leg expected to land first
    current: torch.Tensor      # [B,2,3] estimated current sole center


def _rotate(rotation, point):
    return (rotation @ point[..., None]).squeeze(-1)


class Footholds(nn.Module):
    """Rank reachable landing poses on dense measured support and a learned risk field."""

    def __init__(self, spec):
        super().__init__()
        self.legs = Legs(spec)
        sole = np.asarray(spec.sole, dtype=np.float32)
        samples, weights = sole_quadrature(sole)
        center = np.asarray(spec.sole_center, dtype=np.float32)
        self.register_buffer("footprint", torch.from_numpy(sole[:, :2] - center[:2]))
        self.register_buffer("samples", torch.from_numpy(samples - center[:2]))
        self.register_buffer("weights", torch.from_numpy(weights / weights.sum()))
        ids = np.asarray(spec.leg_ids)
        self.register_buffer("nominal", torch.tensor(spec.nominal, dtype=torch.float32)[ids])
        scale = torch.tensor(spec.action_scale, dtype=torch.float32)[ids]
        self.register_buffer("action_lo", self.nominal - scale)
        self.register_buffer("action_hi", self.nominal + scale)
        offsets = torch.cartesian_prod(
            torch.tensor([-.10, -.055, -.018, .018, .055, .10, .145, .19]),
            torch.tensor([-.082, -.042, 0., .042, .082]),
        )
        self.register_buffer("offsets", offsets)
        radius = int(np.ceil((np.linalg.norm(sole[:, :2] - center[:2], axis=-1).max() + SOLE_MARGIN) / PLAN_STEP)) + 1
        axis = torch.arange(-radius, radius + 1)
        self.register_buffer("cell_offsets", torch.cartesian_prod(axis, axis))
        self.register_buffer("origin", torch.tensor(LOCAL_ORIGIN, dtype=torch.float32))
        self.register_buffer("toe", torch.tensor(TOE_XYZ, dtype=torch.float32) - torch.from_numpy(center))
        self.register_buffer("side", torch.tensor([1., -1.]))
        self.register_buffer("travel_speed", torch.tensor([9., 7., 6., 11., 9., 6.]))

    def support(self, grid, candidates, yaw):
        """Require every fine-grid cell intersected by the full sole to share a visible plane."""
        xys = candidates[..., None, :]
        indices = torch.floor((xys - self.origin) / PLAN_STEP).long() + self.cell_offsets
        ix, iy = indices.unbind(-1)
        in_grid = (ix >= 0) & (ix < PLAN_SHAPE[0]) & (iy >= 0) & (iy < PLAN_SHAPE[1])
        linear = ix.clamp(0, PLAN_SHAPE[0] - 1) * PLAN_SHAPE[1] + iy.clamp(0, PLAN_SHAPE[1] - 1)
        height, visible = grid.flatten(2).unbind(1)
        batch = torch.arange(len(grid), device=grid.device)[:, None, None, None]
        observed = height[batch, linear]
        seen = (visible[batch, linear] > 0.5) & in_grid

        # Separating-axis test of the yawed sole polygon and each axis-aligned grid cell.
        rot = yaw_rotation(yaw)[..., :2, :2]
        polygon = self.footprint @ rot.transpose(-2, -1)
        edge = polygon.roll(-1, dims=-2) - polygon
        normals = F.normalize(torch.stack((-edge[..., 1], edge[..., 0]), -1), dim=-1)
        xy_axes = torch.eye(2, device=rot.device).expand(len(grid), -1, -1)
        axes = torch.cat((xy_axes, normals), -2)
        projected_poly = polygon @ axes.transpose(-2, -1)
        poly_low, poly_high = projected_poly.amin(-2), projected_poly.amax(-2)
        offsets = self.origin + (indices.to(grid.dtype) + .5) * PLAN_STEP - xys
        projection = torch.einsum("bkli,biq->bklq", offsets.flatten(1, 2), axes.transpose(-2, -1))
        projection = projection.unflatten(1, candidates.shape[1:3])
        half_proj = axes.abs().sum(-1)[:, None, None, None] * (PLAN_STEP / 2 + SOLE_MARGIN)
        overlap = ((projection + half_proj > poly_low[:, None, None, None] + 1e-6)
                   & (projection - half_proj < poly_high[:, None, None, None] - 1e-6)).all(-1)

        pass_vis = (~overlap | seen).all(-1) & overlap.any(-1)
        high = observed.masked_fill(~overlap, -torch.inf).amax(-1)
        low = observed.masked_fill(~overlap, torch.inf).amin(-1)
        count = overlap.sum(-1).clamp_min(1)
        z = (observed * overlap).sum(-1) / count - HEIGHT_CENTER
        pass_height = (high - low <= .024) & (z > -.58) & (z < -.13)
        # The curved toe is outside the load-bearing polygon. Check its clearance separately.
        toe_xy = candidates + _rotate(rot, self.toe[:2])[:, None, None]
        tx, ty = torch.floor((toe_xy - self.origin) / PLAN_STEP).long().unbind(-1)
        toe_index = tx.clamp(0, PLAN_SHAPE[0] - 1) * PLAN_SHAPE[1] + ty.clamp(0, PLAN_SHAPE[1] - 1)
        rows = batch.squeeze(-1)
        toe_known = (visible[rows, toe_index] > .5) & (tx >= 0) & (tx < PLAN_SHAPE[0])
        toe_known &= (ty >= 0) & (ty < PLAN_SHAPE[1])
        toe_height = height[rows, toe_index] - HEIGHT_CENTER
        toe_clear = toe_known & (toe_height - z <= self.toe[2] - TOE_RADIUS + .006)
        return z, pass_vis & pass_height & toe_clear, polygon[..., 1].abs().amax(-1)

    def risk_samples(self, logits, points, yaw):
        """Area-weighted risk and directional contrast over each yawed Q1 sole."""
        prob = logits.detach().sigmoid().unsqueeze(1)
        padded = F.pad(prob, (1, 1, 1, 1), mode="replicate")
        gx = padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]
        gy = padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]
        field = torch.cat((prob, gx, gy), dim=1)
        rot = yaw_rotation(yaw)[..., :2, :2]
        sole = self.samples @ rot.transpose(-2, -1)
        sample_xy = points[..., None, :] + sole[:, None, None]
        crop_origin = self.origin + points.new_tensor((0., 5 * LOCAL_STEP))
        crop_extent = points.new_tensor((27 * LOCAL_STEP, 20 * LOCAL_STEP))
        coords = 2 * (sample_xy - crop_origin) / crop_extent - 1
        n, candidates, feet, samples, _ = coords.shape
        grid = coords.flip(-1).reshape(n, candidates * feet, samples, 2)
        sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=False)
        result = (sampled * self.weights).sum(-1).transpose(1, 2).unflatten(1, (candidates, feet))
        return result

    @torch.no_grad()
    def forward(self, sensors, risk_logits):
        batch = sensors["q"].shape[0]
        if batch <= 32:
            return self._plan_batch(sensors, risk_logits)
        chunks = []
        for begin in range(0, batch, 32):
            part = slice(begin, begin + 32)
            chunks.append(self._plan_batch({key: value[part] for key, value in sensors.items()}, risk_logits[part]))
        return Plan(*(torch.cat(field, dim=0) for field in zip(*chunks)))

    def _plan_batch(self, sensors, risk_logits):
        q = self.legs.angles(sensors["q"])
        current_pelvis, current_rotation = self.legs(q)
        nominal_pelvis, _ = self.legs(self.nominal)
        level = level_rotation(sensors["imu"][..., 3:])
        current = _rotate(level[:, None], current_pelvis)
        nominal = _rotate(level[:, None], nominal_pelvis)
        sine, cosine, duty = sensors["gait"].unbind(-1)
        phase = (torch.atan2(sine, cosine) / (2 * np.pi)).remainder(1.)
        cycle = (phase[:, None] + phase.new_tensor([0., .5])).remainder(1.)
        # Next touchdown, truncated to the 120 ms prediction horizon used by upstream LoNG.
        lead = ((1. - cycle) / sensors["timing"][..., 3:4]).clamp(.04, .12)
        first = cycle.argmax(-1)
        command, goal = sensors["command"], sensors["goal"]
        moving = (duty < .999) & (goal.norm(dim=-1) > .04)
        heading = torch.atan2(goal[:, 1], goal[:, 0]).clamp(-.65, .65)
        yaw = (.48 * heading + .1 * command[:, 2]).clamp(-.38, .38)
        rotation = yaw_rotation(yaw)

        direction = F.normalize(goal, dim=-1)
        initial_travel = command[:, None, :2] * lead[..., None]
        target_ref = nominal[..., :2] + initial_travel + .065 * direction[:, None]
        offsets = self.offsets[:, None] * torch.stack((self.side.square(), self.side), -1)
        candidates = target_ref[:, None] + offsets[None]
        z, clear, lateral_extent = self.support(sensors["plan_grid"], candidates, yaw)
        # Check center separation both against other candidates and the contralateral stance.
        separation = (candidates[..., 1] - current.flip(1)[:, None, :, 1]) * self.side
        center_bound = lateral_extent[:, None, None] + .018
        lateral_ok = (candidates[..., 1] * self.side >= center_bound) & (separation >= 2 * center_bound)
        support = clear & lateral_ok & moving[:, None, None]
        risk = self.risk_samples(risk_logits, candidates, yaw)

        # Rank near the desired progression, with tolerance for a small lateral detour.
        err = (candidates - target_ref[:, None]) * candidates.new_tensor([1., 1.4])
        route_cost = err.square().sum(-1).sqrt()
        score = route_cost + .08 * risk[..., 0] + .1 * (z - nominal[:, None, :, 2]).abs()
        score = score.masked_fill(~support, torch.inf)
        ids = score.topk(k=6, dim=1, largest=False).indices
        xyz = torch.cat((candidates, z[..., None]), -1)
        trial = xyz.gather(1, ids[..., None].expand(-1, -1, -1, 3))
        trial_risk = risk.gather(1, ids[..., None].expand(-1, -1, -1, 3))
        valid = support.gather(1, ids)
        targets = trial.clone()
        targets[..., :2] -= initial_travel[:, None]
        future_yaw = yaw_rotation(command[:, 2:3] * lead)
        pelvis_from_heading = (future_yaw @ level[:, None]).transpose(-2, -1)
        targets = _rotate(pelvis_from_heading[:, None], targets)
        desired = pelvis_from_heading @ rotation[:, None]
        travel = (lead + .04)[..., None] * self.travel_speed
        qtrial = q[:, None].expand(-1, ids.shape[1], -1, -1)
        if bool(valid.any()):
            solved, reachable = self.legs.solve(
                qtrial, targets, desired[:, None], travel=travel[:, None],
                lower_action=self.action_lo, upper_action=self.action_hi,
                position_tolerance=.004, angle_tolerance=.052,
            )
            valid &= reachable
        else:
            solved = qtrial
        best = valid.to(torch.int64).argmax(dim=1, keepdim=True)
        matched = valid.any(dim=1)
        target = trial.gather(1, best[..., None].expand(-1, -1, -1, 3)).squeeze(1)
        target = torch.where(matched[..., None], target, current)
        angles = solved.gather(1, best[..., None].expand(-1, -1, -1, 6)).squeeze(1)
        angles = torch.where(matched[..., None], angles, q)

        # Sample the current-foot risk when an observed reachable landing is absent.
        current_rotation = level[:, None] @ current_rotation
        fallback_yaw = torch.atan2(current_rotation[..., 1, 0], current_rotation[..., 0, 0]).mean(-1)
        fallback_risk = self.risk_samples(risk_logits, current[:, None, :, :2], fallback_yaw).squeeze(1)
        target_risk = trial_risk.gather(1, best[..., None].expand(-1, -1, -1, 3)).squeeze(1)
        target_risk = torch.where(matched[..., None], target_risk, fallback_risk)
        old_xy, landing_xy = current[..., :2], target[..., :2]
        first_step = F.one_hot(first, num_classes=2).bool()
        first_support = torch.where(first_step[..., None], landing_xy, old_xy)
        path = torch.stack((old_xy.mean(1), first_support.mean(1), landing_xy.mean(1)), dim=1)
        return Plan(target, yaw[:, None].expand(-1, 2), angles, matched, target_risk, path, first, current)
