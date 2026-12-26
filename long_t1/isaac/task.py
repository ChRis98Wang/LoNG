"""Batched T1 task math. No simulator imports or per-environment host transfers.

All positions use the same environment-local frame in metres, with z up. Box
rows contain (x, y, half_x, half_y, top_z), padded to a common K with top_z=0.
The scene IDs follow flat, post, l_wall, u_wall, stairs, mixed in that order.
"""
import math
from functools import lru_cache

import torch
from torch import Tensor

DT = 0.02


def goal_features(delta_xy: Tensor, heading: Tensor) -> Tensor:
    """Body-local displacement and signed heading error to the actor's 5 inputs."""
    distance = torch.linalg.vector_norm(delta_xy, dim=-1)
    direction = delta_xy * torch.rsqrt(distance.square() + .01)[:, None]
    return torch.cat((direction, torch.stack(
        (torch.log1p(distance), heading.cos(), heading.sin()), dim=-1)), dim=-1)


def sample_goals(scene_ids: Tensor, *, generator=None, warmup=False,
                 dtype=torch.float32) -> Tensor:
    """Draw [x, y, yaw] for the environments being reset.

    With warmup enabled only flat episodes change. We mix 10% standing, 10%
    turning in place, 40% close walks starting *outside* the 0.5 m tolerance,
    and 40% ordinary walking. Evaluate with warmup off and keep these easy
    episodes out of the regular curriculum's promotion statistics.
    """
    if scene_ids.ndim != 1:
        raise ValueError("expected a vector of scene IDs")
    choice, x, y, yaw, sign, kind = torch.rand(
        (6, scene_ids.numel()), device=scene_ids.device, dtype=dtype,
        generator=generator).unbind()
    side_y, angle = 2 * y - 1, 2 * yaw - 1
    turn = ((sign >= .5).to(dtype) * 2 - 1) * (.55 + .80 * x)
    radius = .90 + .80 * y
    straight = choice < .8
    flat_x = torch.where(straight, .8 + 1.1 * x, radius * turn.cos())
    flat_y = torch.where(straight, .25 * side_y, radius * turn.sin())
    flat_yaw = torch.where(straight, .22 * angle, turn)
    if warmup:
        flat_x = torch.where(kind < .6, .55 + .35 * x, flat_x)
        flat_y = torch.where(kind < .6, .09 * side_y, flat_y)
        flat_yaw = torch.where(kind < .6, .12 * angle, flat_yaw)
        flat_x = flat_x.masked_fill(kind < .2, 0)
        flat_y = flat_y.masked_fill(kind < .2, 0)
        flat_yaw = torch.where(kind < .2, turn, flat_yaw).masked_fill(kind < .1, 0)
    flat = scene_ids == 0
    far = scene_ids >= 4
    far_min = 3.3 + .65 * (scene_ids == 5).to(dtype)
    other_x = torch.where(far, far_min + (4.8 - far_min) * x, 2.35 + .85 * x)
    other_y = torch.where(far, .35 * side_y, .18 * side_y)
    return torch.stack((torch.where(flat, flat_x, other_x),
                        torch.where(flat, flat_y, other_y),
                        torch.where(flat, flat_yaw, .60 * angle)), dim=-1)


def elevation(boxes: Tensor, xy: Tensor) -> Tensor:
    """Highest surface at [N,...,2] queries on a z=0 floor, including box edges."""
    if (boxes.ndim != 3 or boxes.shape[-1] != 5 or xy.ndim < 2 or
            xy.shape[-1] != 2 or xy.size(0) != boxes.size(0)):
        raise ValueError("expected boxes [N,K,5] and xy [N,...,2]")
    if boxes.size(1) == 0:
        return xy.new_zeros(xy.shape[:-1])
    points = xy.reshape(xy.size(0), math.prod(xy.shape[1:-1]), 2)
    x, y, hx, hy, top = boxes[:, None].unbind(-1)
    inside = (points[..., 0:1] - x).abs() <= hx
    inside &= (points[..., 1:2] - y).abs() <= hy
    return (inside * top).amax(-1).clamp_min(0).reshape(xy.shape[:-1])


@lru_cache(maxsize=16)
def _lattices(device, dtype):
    """One immutable table per device and precision for all three grid scales."""
    def centres(nx, ny, step, x0):
        xs = (torch.arange(nx, device=device, dtype=dtype) + .5) * step + x0
        ys = (torch.arange(ny, device=device, dtype=dtype) + .5 - ny / 2) * step
        return torch.stack(torch.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)

    return torch.cat((centres(40, 30, .05, -.4), centres(32, 32, .20, -3.2),
                      centres(6, 6, .03, -.09)))


def terrain_targets(boxes: Tensor, pos: Tensor, yaw: Tensor, feet: Tensor,
                    nominal_height: float = .4, *, lookup=None) -> dict[str, Tensor]:
    """Privileged critic fields. The decoder uses terrain[:, 0, :27, 5:25].

    feet holds sphere/wheel centres in FL, FR, RL, RR order. Each foot patch
    shares the body's yaw. All heights use the same plane as the depth grid.
    """
    n = pos.size(0)
    if boxes.size(1) == 0 and lookup is None:
        # Flat lanes still have a varying root height. Preserve that exact
        # critic/reconstruction target without projecting 2368 XY samples.
        z = (nominal_height - pos[:, 2]).view(n, 1, 1)
        return {"terrain": z[:, None].expand(-1, 1, 40, 30),
                "wide": z[:, None].expand(-1, 1, 32, 32),
                "feet": z.expand(-1, 4, 36)}
    samples = _lattices(pos.device, pos.dtype)
    c, s = yaw.cos(), yaw.sin()
    rotation = torch.stack((c, s, -s, c), -1).reshape(n, 2, 2)
    offsets = torch.bmm(samples.expand(n, -1, -1), rotation)
    local, wide, sole = offsets.split((1200, 1024, 36), dim=1)
    xy = pos[:, None, :2]
    foot_xy = feet[:, :, None, :2] + sole[:, None]
    queries = torch.cat((local + xy, wide + xy, foot_xy.flatten(1, 2)), dim=1)
    z = (elevation(boxes, queries) if lookup is None else lookup(queries)) - (pos[:, 2:3] - nominal_height)
    local_z, wide_z, foot_z = z.split((1200, 1024, 144), dim=1)
    return {"terrain": local_z.reshape(n, 1, 40, 30),
            "wide": wide_z.reshape(n, 1, 32, 32),
            "feet": foot_z.reshape(n, 4, 36)}


@lru_cache(maxsize=16)
def _geometry(device, dtype):
    return torch.tensor([[.022, .022, .070, .070],
                         [.215, .215, .235, .235],
                         [math.hypot(.021555, .21228)] * 2 + [.245, .245],
                         [.0066, .0066, -.0068, -.0068],
                         [.378, .378, .330, .330]],
                        device=device, dtype=dtype).unbind()


def ground_clearance(boxes: Tensor, pos: Tensor, feet: Tensor) -> tuple[Tensor, Tensor]:
    """Body height [N] and vertical gaps [N,4] under the feet and rear wheels."""
    radii = _geometry(pos.device, pos.dtype)[0]
    if boxes.size(1) == 0:
        return pos[:, 2], feet[..., 2] - radii
    z = elevation(boxes, torch.cat((pos[:, None, :2], feet[..., :2]), 1))
    return pos[:, 2] - z[:, 0], feet[..., 2] - radii - z[:, 1:]


def lift_bias(swing: Tensor, height: float) -> Tensor:
    """Optional 12-D sagittal IK displacement relative to standing, in radians."""
    _, a, b, x, z = _geometry(swing.device, swing.dtype)

    def angles(down):
        cosine = (x.square() + down.square() - a.square() - b.square()) / (2 * a * b)
        knee = -cosine.clamp(-.999, .999).acos()
        pitch = torch.atan2(-x, down) - torch.atan2(b * knee.sin(), a + b * knee.cos())
        return torch.stack((torch.zeros_like(pitch), pitch, knee), -1)

    return (angles(z - swing * height) - angles(z)).flatten(1)


def reward_rates(*, robot, distance, heading, speed, tilt, angular, force, slip, gap,
           phase, action, previous, older, gate, near, failed, standing):
    """Per-second [stability, navigation] rates and mean absolute contact error.

    Scalar state and boolean gate tensors have shape [N]. The caller owns the
    arrival latch, physical termination, timeout and continuous hold counters.
    """
    desired = phase.stance
    match_error = ((force > 5).to(desired.dtype) - desired).abs().mean(-1)
    target = robot["clearance_m"] * phase.swing
    miss = (target - gap).clamp(0., .10).mean(-1)
    accel = (action - 2 * previous + older).square().sum(-1)
    size = action.square().sum(-1)
    stability = (1. - 3. * tilt - .045 * angular.square().sum(-1)
                 - robot["contact_weight"] * match_error
                 - robot["clearance_weight"] * miss / .05
                 - .6 * slip.mean(-1) - .001 * (force - 125).clamp_min(0).sum(-1)
                 - .01 * accel - .005 * size - 50 * failed)

    def kernel(error, scale):
        return (1. + (error / scale).square()).reciprocal()

    position = .5 * kernel(distance, 2.5) + 10. * kernel(distance, .25)
    yaw = .25 * kernel(heading, 1.5) + 7.5 * kernel(heading, .1)
    navigation = (gate * position + near * yaw
                  + 2 * standing * kernel(speed, .12) - 100 * failed
                  - .05 * accel - .005 * size)
    return torch.stack((stability, navigation), -1), match_error


def reward(**kwargs):
    """Per-step rewards for standalone tensor checks at the reference control rate."""
    rates, error = reward_rates(**kwargs)
    return DT * rates, error
