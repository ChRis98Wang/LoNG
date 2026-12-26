"""Sensor-only policy replay. This module has no motor or simulator interface."""

from collections import deque
import math
import torch

from .isaac.frames import HeadToF
from .isaac.task import DT, lift_bias
from .isaac.world import specification
from .odometry import LegOdometry
from .phase import PhaseClock, PhaseConfig
from .run import make_model


class Shadow:
    """One robot. Time is monotonic seconds in the same clock for IMU and exposure."""

    @classmethod
    def load(cls, path, goal, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = make_model(cfg, device)
        model.load_state_dict(checkpoint["model"])
        return cls(cfg, model, goal)

    def __init__(self, cfg, model, goal):
        if (
            cfg.get("actor_schema") != "t1-odo-z-v1"
            or cfg["phase"]["sync_gain"]
            or cfg["isaac"]["depth_mode"] != "axial"
        ):
            raise ValueError("Expected a sensor-only optical-Z checkpoint")
        self.cfg, self.model = cfg, model.eval()
        self.device = next(model.parameters()).device
        _, home, limits = specification()
        self.home = torch.tensor(home, device=self.device)
        self.lo, self.hi = self.home.new_tensor(limits).T
        self.scale = self.home.new_tensor(cfg["robot"]["action_scale"]).repeat(4)
        self.clock = PhaseClock(1, PhaseConfig(**cfg["phase"]), dt=DT, device=self.device)
        self.odom = LegOdometry(1, self.home, cfg["camera"])
        self.camera = HeadToF(cfg, 1, self.device, False)
        self.ids = torch.arange(1, device=self.device)
        self.frames = deque(maxlen=math.ceil(cfg["camera"]["max_age"] / DT) + 2)
        self.reset(goal)

    def _vector(self, data, length):
        v = torch.as_tensor(data, device=self.device, dtype=torch.float32)
        if v.shape != (length,) or not torch.isfinite(v).all():
            raise ValueError(f"Expected {length} finite measurements")
        return v

    @torch.no_grad()
    def reset(self, goal):
        self.command = self._vector(goal, 3)[None]
        self.last = self.home.new_zeros(1, 12)
        self.state = self.model.initial_state(1)[:2]
        self.clock.reset(self.ids, phase=self.cfg["robot"]["initial_phase"])
        self.camera.restart()
        self.camera.reset(self.ids)
        self.odom.reset(self.ids)
        self.frames.clear()
        self.time = self.capture = self.moving = None
        self.fault = False

    @torch.no_grad()
    def step(self, now, gyro, gravity, q, dq, wheel, *, depth_z=None, exposure=None):
        """Return a diagnostic prediction in radians, never a hardware command.
        Feed projected gravity and body angular rate, actual joint angles and velocities,
        and two passive wheel rates. Omit both depth arguments between notifications.
        Any rejected packet latches a fault until explicit reset.
        """
        if self.fault:
            raise RuntimeError("Reset shadow state after a rejected sample")
        self.fault = True
        if not math.isfinite(now) or (self.time is not None and abs(now - self.time - DT) > 0.005):
            raise ValueError("Invalid 50 Hz control clock")
        if (depth_z is None) != (exposure is None):
            raise ValueError("Missing depth or exposure time")
        w, g, q, v, spin = [
            self._vector(a, k) for a, k in zip((gyro, gravity, q, dq, wheel), (3, 3, 12, 12, 2))
        ]
        if not 0.90 <= g.norm() <= 1.10:
            raise ValueError("Expected projected unit gravity")
        inp = torch.cat((w, g, q - self.home, 0.05 * v, 0.05 * spin, self.last[0]))[None]
        old = self.clock.observe()
        proprio, goal, body, camera = self.odom.measure(inp, old.stance, self.command)
        self.frames.append((now, body, camera))
        if depth_z is not None:
            if (
                not math.isfinite(exposure)
                or not 0 <= now - exposure <= self.camera.sensor.max_age
                or (self.capture is not None and exposure <= self.capture)
            ):
                raise ValueError("Stale, future or out-of-order depth")
            stamp, base, cam = min(self.frames, key=lambda row: abs(row[0] - exposure))
            if exposure < self.frames[0][0] or abs(stamp - exposure) > 0.0125:
                raise ValueError("No body pose at exposure")
            depth = torch.as_tensor(depth_z, device=self.device, dtype=torch.float32)
            sensor = self.camera.sensor
            if (
                depth.shape != (self.camera.height, self.camera.width)
                or not ((depth >= sensor.min_depth) & (depth <= sensor.max_depth)).any()
            ):
                raise ValueError("Expected a valid 190x288 optical-Z image in metres")
            grid = self.camera.raster(depth[None], cam, base, exposure)
            self.camera.actor.push(grid, base, exposure, self.ids == 0)
            self.capture = exposure
        if self.capture is None or now - self.capture > self.camera.sensor.max_age:
            raise ValueError("No fresh head ToF")
        self.time = now
        grid, timing = self.camera.actor.observe(body, now)
        phase = old if self.moving is None else self.clock.step(self.moving)
        self.obs = dict(proprio=proprio, goal=goal, phase=phase.features, grid=grid, timing=timing)
        self.moving = (goal[:, 2].expm1() > self.cfg["task"]["pos_tol_m"]) | (
            torch.atan2(goal[:, 4], goal[:, 3]).abs() > self.cfg["task"]["yaw_tol_rad"]
        )
        action, self.state = self.model.act(self.obs, self.state)
        self.last = action.clamp(-1, 1)
        target = self.home + self.scale * self.last
        lift = self.cfg["robot"]["lift_bias_m"]
        if lift:
            target += lift_bias(self.clock.preview(self.moving).swing, lift)
        if not torch.isfinite(action).all() or not torch.isfinite(target).all():
            raise ValueError("Non-finite model output")
        self.fault = False
        return target[0].clamp(self.lo, self.hi)
