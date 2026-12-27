"""Episode diagnostics for the T1 headless Manager. No policy or reward inputs."""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .staged import BASE_HIT_N, FLOOR_HIT_N
from .task import DT
from .world import FEET

# Isaac Lab histories are newest first. Ticks and physical substeps are one-based
# (the initial pose at reset is tick 0). Time denotes the END of a physical step.
_POSE = 13
_LAGS = (5, 2, 1, 0)
_FIRST = 12


def _pose_row(sample):
    tick, x, y, z, height, qx, qy, qz, qw, vx, vy, vz, yaw_rate = map(float, sample)
    # Isaac Lab 3.1 root_link_pose_w is xyzw. Do these conversions at episode
    # end on the CPU instead of adding trigonometry to every simulation step.
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1, min(1, 2 * (qw * qy - qz * qx))))
    tilt = math.acos(max(-1, min(1, 1 - 2 * (qx * qx + qy * qy))))
    return {
        "tick": int(tick),
        "time_s": tick * DT,
        "base_x_m": x,
        "base_y_m": y,
        "base_z_m": z,
        "height_m": height,
        "roll_deg": math.degrees(roll),
        "pitch_deg": math.degrees(pitch),
        "tilt_deg": math.degrees(tilt),
        "vx_m_s": vx,
        "vy_m_s": vy,
        "vz_m_s": vz,
        "yaw_rate_rad_s": yaw_rate,
    }


class ContactAudit:
    """Keep a short pose ring, one first-hit latch and the current physics window."""

    def __init__(self, state, *, pairs=None, require_pairs=False):
        self.names = tuple(state._contact_sensor.sensor_names)
        self.nonfeet = [i for i, name in enumerate(self.names) if name not in FEET]
        self.base = self.names.index("BASELINK")
        self.staged = state.staged
        cfg = state.signals.cfg
        self.hard_n = cfg.get("light_touch_max_peak_n", 60.0)
        self.toy_n = cfg.get("collision_force_threshold_n", 0.5)
        n = state.num_envs
        self.index = torch.arange(n, device=state.device)
        self.poses = torch.zeros(n, max(_LAGS) + 1, _POSE, device=state.device)
        self.first = torch.zeros(n, _FIRST, device=state.device)
        self.slot = 0
        self.pairs = pairs
        if pairs is None and (require_pairs or os.environ.get("LONG_CONTACT_PAIRS") == "1"):
            from .contact_pairs import build_pair_trace

            self.pairs = build_pair_trace(state)
        self.reset(slice(None))

    def reset(self, ids):
        self.poses[ids, :, 0] = -1
        self.first[ids] = 0

    def pose(self, ticks, pos, quat, height, velocity, yaw_rate, reset_ids):
        """Capture only reset rows on partial reset. Do not advance surviving rings twice."""
        sample = torch.cat(
            (
                ticks[:, None],
                pos,
                height[:, None],
                quat,
                velocity[:, :3],
                yaw_rate[:, None],
            ),
            -1,
        )
        if reset_ids is None:
            self.slot = (self.slot + 1) % self.poses.shape[1]
            self.poses[:, self.slot] = sample
        else:
            self.poses[reset_ids, self.slot] = sample[reset_ids]
            self.poses[reset_ids, self.slot, 0] = 0

    def observe(self, ticks, net, floor, impact, load):
        """Latch the first accepted toy-event onset, before debounce can mask later contacts."""
        self.net, self.floor = net, floor
        self.partners = self.pairs.history() if self.pairs is not None else None
        # Use the SAME masked residual as ToySignals. In mixed training no
        # physical toy can be hit in walk/stop rows. Their raw forces still
        # matter for the separate non-foot termination check below.
        steps = impact.shape[1]
        peak, body = impact.max(-1)
        h = steps - 1 - (peak > self.toy_n).int().flip(1).argmax(1)
        rows = self.index
        link = body[rows, h]
        pair = (
            self.partners[rows, h, link]
            if self.partners is not None
            else -torch.ones_like(h)
        )
        record = torch.cat(
            (
                torch.stack((ticks, h, link, peak[rows, h], pair, load), 1),
                net[rows, h, link],
                floor[rows, h, link],
            ),
            1,
        )
        new = (load > self.toy_n) & (self.first[:, 0] == 0)
        self.first.copy_(torch.where(new[:, None], record, self.first))

    def pack(self, ids):
        """Only gather finished rows. The Manager calls this before resetting sensor data."""
        net, floor = self.net[ids], self.floor[ids]
        forces = torch.cat(
            (
                net,
                floor,
                (net - floor).norm(dim=-1, keepdim=True),
                floor.norm(dim=-1, keepdim=True),
                net.norm(dim=-1, keepdim=True),
            ),
            -1,
        )
        if self.partners is not None:
            forces = torch.cat((forces, self.partners[ids, ..., None]), -1)
            if hasattr(self.pairs, "source_history"):
                forces = torch.cat((forces, self.pairs.source_history()[ids, ..., None]), -1)
        return torch.cat(
            (
                ids[:, None],
                self.first[ids],
                self.poses[ids].flatten(1),
                forces.flatten(1),
            ),
            1,
        )

    def _event(self, env, rule, link, tick, h, force, limit, net, floor, pair):
        steps = self.net.shape[1]
        row = {
            "rule": rule,
            "link": self.names[link],
            "sensor_index": int(link),
            "tick": int(tick),
            "substep": steps - h,
            "substeps": steps,
            "time_s": (tick - h / steps) * DT,
            "threshold_n": limit,
            "force_n": float(force),
            "net_normal_w_n": net.tolist(),
            "floor_normal_w_n": floor.tolist(),
            "residual_normal_w_n": (net - floor).tolist(),
        }
        row.update(self._partner(env, rule, pair))
        return row

    def _partner(self, env, rule, pair):
        if rule == "floor":
            return {"object": "floor"}
        if rule == "legacy_net":
            return {"object": "unfiltered"}
        result = {"object": "nonfloor_residual"}
        if self.pairs is not None:
            if pair == -2:
                result["multiple_partners"] = True
            elif pair >= 0:
                path = self.pairs.describe(pair, env)
                if path:
                    result["partner_path"] = path
                    if "/Obstacle_" in path:
                        result["object"] = "toy"
        return result

    def details(self, packed, failed, nonfoot):
        env = int(packed[0])
        first = packed[1 : 1 + _FIRST]
        offset = 1 + _FIRST
        ring = packed[offset : offset + self.poses.shape[1] * _POSE].reshape(-1, _POSE)
        trace = []
        if failed:
            for lag in _LAGS:
                sample = ring[(self.slot - lag) % len(ring)]
                if sample[0] >= 0:
                    trace.append(_pose_row(sample))
        onset = None
        if first[0] > 0:
            tick, h, link, force, pair, load = first[:6]
            onset = self._event(
                env,
                "toy_event",
                int(link),
                int(tick),
                int(h),
                force,
                self.toy_n,
                first[6:9],
                first[9:12],
                int(pair),
            )
            onset["tick_peak_n"] = float(load)
        events = []
        if nonfoot:
            data = packed[offset + ring.size :].reshape(
                self.net.shape[1], len(self.names), -1
            )
            tick = int(ring[self.slot, 0])

            def add(rule, body, col, threshold, latest_only=False):
                values = data[:, body, col]
                if latest_only:
                    if not values[0] > threshold:
                        return
                    h = 0
                else:
                    crossings = np.flatnonzero(values > threshold)
                    if not crossings.size:
                        return
                    h = int(crossings[-1])
                raw = data[h, body]
                pair = int(raw[9]) if self.pairs is not None else -1
                event = self._event(
                    env,
                    rule,
                    body,
                    tick,
                    h,
                    values[h],
                    threshold,
                    raw[:3],
                    raw[3:6],
                    pair,
                )
                if rule in ("base_residual", "hard_residual") and len(raw) > 10:
                    source = int(raw[10])
                    path = self.pairs.describe(source, env) if source >= 0 else None
                    if path:
                        event["robot_shape_path"] = path
                    elif source == -2:
                        event["multiple_robot_shapes"] = True
                if rule == "hard_residual" and self.names[body].endswith("_KNEE_Link"):
                    foot = self.names[body].replace("_KNEE_Link", "_FOOT_Link")
                    if foot in self.names:
                        # Same control tick, not necessarily the same toy or substep.
                        foot_force = data[:, self.names.index(foot), 6]
                        event["same_leg_foot_peak_n"] = float(foot_force.max())
                        event["same_leg_foot_contact"] = bool(foot_force.max() > self.toy_n)
                # The floor rule only tests the latest sample. Peak covers the
                # same link and force channel in the entire terminal tick.
                peak_h = len(values) - 1 - int(values[::-1].argmax())
                event["peak_n"] = float(values[peak_h])
                event["peak_time_s"] = (tick - peak_h / len(values)) * DT
                # A different shape may take over between first crossing and peak.
                peak_pair = int(data[peak_h, body, 9]) if self.pairs is not None else -1
                for key, value in self._partner(env, rule, peak_pair).items():
                    event[f"peak_{key}"] = value
                events.append(event)

            for body in self.nonfeet:
                if self.staged:
                    add("floor", body, 7, FLOOR_HIT_N, latest_only=True)
                    if body == self.base:
                        add("base_residual", body, 6, BASE_HIT_N)
                    add("hard_residual", body, 6, self.hard_n)
                else:
                    add("legacy_net", body, 8, FLOOR_HIT_N, latest_only=True)
            events.sort(key=lambda x: (x["time_s"], -x["force_n"]))
        return {
            "nonfoot_triggers": events,
            "first_toy_contact": onset,
            "failure_pose_trace": trace,
            "contact_pair_trace": self.pairs is not None,
        }


def contact_metrics(rows):
    """Rates share the existing episode denominator. Mixed callers pass toy rows only."""
    if not rows or not all("nonfoot_triggers" in row for row in rows):
        return {}
    result = {}
    for key, cause in (
        ("nonfoot_rate", "nonfoot_contact"),
        ("lane_exit_rate", "lane_exit"),
        ("tilt_failure_rate", "tilt"),
        ("low_base_rate", "low_base"),
    ):
        result[key] = sum(cause in r["failure_causes"] for r in rows) / len(rows)
    for key, rule in (
        ("nonfoot_floor_rate", "floor"),
        ("nonfoot_base_rate", "base_residual"),
        ("nonfoot_hard_rate", "hard_residual"),
    ):
        result[key] = sum(
            any(e["rule"] == rule for e in r["nonfoot_triggers"]) for r in rows
        ) / len(rows)
    result["toy_hit_rate"] = sum(r["toy_events"] > 0 for r in rows) / len(rows)
    result["nonfoot_peak_n"] = max(
        (e["peak_n"] for r in rows for e in r["nonfoot_triggers"]), default=0.0
    )
    return result
