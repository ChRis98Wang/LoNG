"""CPU MuJoCo T1 vector environment. No automatic episode reset."""
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
import torch

from .camera import CameraBatch
from .phase import PhaseClock, PhaseConfig
from .task import BUDGET_S, DT, Curriculum, goal_features, lift_bias, reward
from .terrain import SCENES, elevation, layout, model_for, sample_goal

LEGS = ("FL", "FR", "RL", "RR")
RADII = np.array([.022, .022, .07, .07])


def lattice(nx, ny, step, x0):
    """Grid *centres*, matching the projection in tof.py."""
    xs = x0 + (np.arange(nx) + .5) * step
    ys = (np.arange(ny) + .5 - ny / 2) * step
    return np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)


LOCAL = lattice(40, 30, .05, -.4)
WIDE = lattice(32, 32, .20, -3.2)
SOLE = lattice(6, 6, .03, -.09).reshape(36, 2)


def _contacts(m, d, foot_ids):
    """Load-weighted contact slip on static terrain, including wheel rotation."""
    force, slip = np.zeros(4), np.zeros(4)
    hit = False
    wrench, velocity = np.empty(6), np.empty(6)
    for idx, c in enumerate(d.contact):
        a, b = c.geom
        if (m.geom_bodyid[a] == 0) == (m.geom_bodyid[b] == 0):
            continue
        gid = b if m.geom_bodyid[a] == 0 else a
        mj.mj_contactForce(m, d, idx, wrench)
        normal = max(0., wrench[0])
        if gid not in foot_ids:
            hit |= normal > 5
            continue
        j = foot_ids[gid]
        if normal <= 0:
            continue
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, gid, velocity, 0)
        contact_v = velocity[3:] + np.cross(velocity[:3], c.pos - d.geom_xpos[gid])
        tangents = c.frame.reshape(3, 3)[1:]
        force[j] += normal
        slip[j] += normal * np.linalg.norm(tangents @ contact_v)
    return force, slip / np.maximum(force, 1e-6), hit


class T1Env:
    """Call reset(mask) after reading the final observation for bootstrapping."""

    def __init__(self, config, n, seed, workers=0, evaluation=False):
        self.n, self.eval = n, evaluation
        self.robot, self.task = r, t = config["robot"], config["task"]
        self.rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]
        self.clock = PhaseClock(n, PhaseConfig(**config["phase"]), dt=DT)
        self.camera = CameraBatch(n, seed=seed + 1, **config["camera"])
        self.h0 = config["camera"]["nominal_height"]
        self.scene = t["scene"]
        if self.scene not in (*SCENES, "curriculum"):
            raise ValueError(f"unknown scene {self.scene}")
        if not 0 <= r["lift_bias_m"] <= .12 or t["hold_s"] < DT:
            raise ValueError("invalid lift or hold duration")
        self.curriculum = Curriculum(t["window"], t["promote"], t["demote"])
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.models, self.datas, self.boxes = [None]*n, [None]*n, [None]*n
        self.foot_ids, self.names = [None]*n, [None]*n
        self.goals = np.zeros((n, 3))
        self.ticks, self.limit, self.hold = np.zeros((3, n), dtype=np.int64)
        self.arrived, self.captured = np.zeros((2, n), dtype=bool)
        self.prev, self.older, self.target = np.zeros((3, n, 12))
        self.force, self.slip = np.zeros((2, n, 4))
        self.bad = np.zeros(n, dtype=bool)
        self.scale = np.tile(r["action_scale"], 4)
        if self.scale.shape != (12,) or not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("expected three positive action scales")
        m = model_for("flat", 0, r["kp"], r["kd"])
        self.home = m.key_ctrl[0].copy()
        self.lo, self.hi = m.actuator_ctrlrange.T.copy()
        self.qidx = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.vidx = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.widx = [m.joint(leg + "_FOOT_Joint").dofadr[0] for leg in LEGS[2:]]
        self.sites = [m.site("sole_" + leg).id for leg in LEGS]
        self.hold_ticks = round(t["hold_s"] / DT)
        self.stats = np.zeros((n, 4))
        self.prev_contact = np.zeros((n, 4), dtype=bool)
        self.touch_count, self.touch_sum = np.zeros((2, n, 4))

    def close(self):
        if self.pool:
            self.pool.shutdown()

    def reset(self, mask=None):
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError("reset mask must have one entry per environment")
        for i in np.flatnonzero(mask):
            rng = self.rng[i]
            name = SCENES[self.curriculum.level] if self.scene == "curriculum" else self.scene
            seed = 0 if name == "flat" else int(rng.integers(2**31))
            self.names[i], self.boxes[i] = name, layout(name, seed)
            m = model_for(name, seed, self.robot["kp"], self.robot["kd"])
            if m is not self.models[i]:
                self.models[i], self.datas[i] = m, mj.MjData(m)
                self.foot_ids[i] = {m.geom(f"foot_{leg}").id: j for j, leg in enumerate(LEGS)}
            d = self.datas[i]
            mj.mj_resetDataKeyframe(m, d, 0)
            mj.mj_forward(m, d)
            self.goals[i] = sample_goal(name, rng)
            self.limit[i] = round(BUDGET_S[name] / DT)
            self.force[i], self.slip[i], self.bad[i] = _contacts(m, d, self.foot_ids[i])
        self.clock.reset(mask, phase=self.robot["initial_phase"])
        self.camera.reset(mask)
        self.ticks[mask] = self.hold[mask] = 0
        self.arrived[mask] = self.captured[mask] = False
        self.target[mask] = self.home
        self.prev[mask] = self.older[mask] = 0
        self.stats[mask] = self.touch_count[mask] = self.touch_sum[mask] = 0
        self.prev_contact[mask] = self.force[mask] > 5
        return self._observe(mask)

    def _advance(self, i):
        m, d = self.models[i], self.datas[i]
        start = d.ctrl.copy()
        increment = (self.target[i] - start) * .25
        # Four interpolated target samples at 200 Hz. PD evaluated at 1 kHz.
        for j in (1, 2, 3, 4):
            d.ctrl[:] = start + j * increment
            mj.mj_step(m, d, nstep=5)
        mj.mj_forward(m, d)
        self.force[i], self.slip[i], self.bad[i] = _contacts(m, d, self.foot_ids[i])

    def _observe(self, refresh=None):
        n = self.n
        pos = np.stack([d.qpos[:3] for d in self.datas])
        rot = np.stack([d.body("BASELINK").xmat for d in self.datas]).reshape(n, 3, 3)
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        transforms = np.tile(np.eye(4), (n, 1, 1))
        transforms[:, 0, 0] = transforms[:, 1, 1] = c
        transforms[:, 0, 1], transforms[:, 1, 0] = -s, s
        transforms[:, :3, 3] = pos
        grid, timing = self.camera.step(self.models, self.datas, self.ticks, transforms)
        delta = self.goals[:, :2] - pos[:, :2]
        local_xy = np.einsum("bi,bij->bj", delta, transforms[:, :2, :2])
        self.distance = np.linalg.norm(delta, axis=1)
        self.heading = (self.goals[:, 2] - yaw + np.pi) % (2*np.pi) - np.pi
        self.tilt = 1.0 - rot[:, 2, 2]
        q = np.stack([d.qpos[self.qidx] for d in self.datas])
        v = np.stack([d.qvel for d in self.datas])
        self.speed = np.linalg.norm(v[:, :2], axis=1)
        self.angular = v[:, 3:6]
        self.height = np.empty(n)
        self.gap = np.empty((n, 4))
        terrain = np.empty((n, 1, 40, 30))
        wide = np.empty((n, 1, 32, 32))
        feet = np.empty((n, 4, 36))
        for i, (d, boxes) in enumerate(zip(self.datas, self.boxes)):
            xy, R = pos[i, :2], transforms[i, :2, :2].T
            origin = pos[i, 2] - self.h0
            sole = d.site_xpos[self.sites]
            terrain[i, 0] = elevation(boxes, LOCAL @ R + xy) - origin
            wide[i, 0] = elevation(boxes, WIDE @ R + xy) - origin
            feet[i] = elevation(boxes, (SOLE @ R)[None] + sole[:, None, :2]) - origin
            self.height[i] = pos[i, 2] - elevation(boxes, xy)
            self.gap[i] = sole[:, 2] - RADII - elevation(boxes, sole[:, :2])
        linear = np.einsum("bi,bij->bj", v[:, :3], rot)
        clean = np.column_stack((linear, self.angular, -rot[:, 2], q - self.home,
                                 .05 * v[:, self.vidx], .05 * v[:, self.widx], self.prev))
        prop, goal_xy = clean.copy(), local_xy.copy()
        for i, rng in enumerate(self.rng):
            if refresh is None or refresh[i]:
                prop[i, :35] += rng.normal(0, self.robot["proprio_noise"], 35)
                goal_xy[i] += rng.normal(0, self.robot["goal_noise_m"], 2)
        fields = dict(proprio=prop, goal=goal_features(goal_xy, self.heading),
                      clean_proprio=clean, clean_goal=goal_features(local_xy, self.heading),
                      terrain=terrain, wide=wide, feet=feet, contact=self.force / 100,
                      remaining=np.maximum(0, 1 - self.ticks/self.limit)[:, None])
        obs = {k: torch.tensor(v, dtype=torch.float32) for k, v in fields.items()}
        obs.update(grid=grid, timing=timing, phase=self.clock.observe().features)
        # A partial reset must not consume a surviving row's one-shot new-frame bit.
        if refresh is not None and not refresh.all():
            keep = torch.from_numpy(~refresh)
            for k in obs:
                obs[k][keep] = self.obs[k][keep]
        self.obs = obs
        return obs

    def step(self, raw):
        """Returns terminal obs, two rewards, terminated, truncated, completed records."""
        a = raw.detach().cpu().numpy()
        if a.shape != (self.n, 12) or not np.isfinite(a).all():
            raise ValueError("expected [B,12] finite joint actions")
        a = np.clip(a, -1, 1)
        # Use the same (possibly noisy) goal reading as the policy, never hidden pose truth.
        goal = self.obs["goal"]
        moving = ((goal[:, 2].expm1() > self.task["pos_tol_m"]) |
                  (torch.atan2(goal[:, 4], goal[:, 3]).abs() > self.task["yaw_tol_rad"]))
        command = self.home + self.scale * a
        if self.robot["lift_bias_m"]:
            command += lift_bias(self.clock.preview(moving).swing.numpy(), self.robot["lift_bias_m"])
        self.target[:] = np.clip(command, self.lo, self.hi)
        if self.pool:
            list(self.pool.map(self._advance, range(self.n)))
        else:
            for i in range(self.n):
                self._advance(i)
        self.ticks += 1
        older, previous = self.older.copy(), self.prev.copy()
        self.older[:] = previous
        self.prev[:] = a
        obs = self._observe()
        near = self.distance <= self.task["pos_tol_m"]
        pose = near & (np.abs(self.heading) <= self.task["yaw_tol_rad"])
        failed = self.bad | (self.tilt > .5) | (self.height < .21)
        pose &= ~failed
        self.arrived |= near
        self.captured |= pose
        stopped = pose & (self.speed < .15) & (np.abs(self.angular[:, 2]) < .3)
        self.hold = np.where(stopped, self.hold + 1, 0)
        contact = self.force > 5
        phase = self.clock.step(moving, contact)
        obs["phase"] = phase.features
        gate = self.arrived | (self.ticks >= self.limit - self.hold_ticks)
        r, error = reward(robot=self.robot, distance=self.distance, heading=self.heading,
                          speed=self.speed, tilt=self.tilt, angular=self.angular,
                          force=self.force, slip=self.slip, gap=self.gap, phase=phase,
                          action=a, previous=previous, older=older, gate=gate, near=near,
                          failed=failed, standing=stopped)
        final = (self.hold >= self.hold_ticks) | (self.ticks >= self.limit)
        trunc = final & ~failed
        self.stats[:, :3] += np.column_stack((self.slip.mean(1), error, self.tilt))
        self.stats[:, 3] = np.maximum(self.stats[:, 3], self.force.max(1))
        edges = contact & ~self.prev_contact & (phase.activity.numpy()[:, None] > .9)
        self.touch_count += edges
        self.touch_sum += edges * ((phase.phase.numpy() + .5) % 1 - .5)
        self.prev_contact[:] = contact
        completed = []
        for i in np.flatnonzero(trunc | failed):
            # Strict T1 success requires continuous standstill, capture is reported separately.
            success = bool(self.hold[i] >= self.hold_ticks and not failed[i])
            reason = "success" if success else ("failure" if failed[i] else "timeout")
            slip, mae, tilt = self.stats[i, :3] / self.ticks[i]
            row = dict(env=int(i), scene=self.names[i], reason=reason, captured=bool(self.captured[i]),
                       duration_s=float(self.ticks[i]*DT), distance_m=float(self.distance[i]),
                       yaw_error_rad=float(abs(self.heading[i])), slip_m_s=float(slip),
                       phase_mae=float(mae), tilt=float(tilt), peak_sampled_n=float(self.stats[i, 3]))
            for j, leg in enumerate(LEGS):
                count = int(self.touch_count[i, j])
                row[f"touches_{leg}"] = count
                row[f"touch_error_{leg}"] = float(self.touch_sum[i, j]/count) if count else None
            completed.append(row)
            if self.scene == "curriculum" and not self.eval:
                self.curriculum.record(self.names[i], success)
        return obs, torch.tensor(r, dtype=torch.float32), torch.from_numpy(failed), torch.from_numpy(trunc), completed
