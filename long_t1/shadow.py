"""Sensor-only policy replay. This module has no motor or simulator interface."""

import math
from collections import deque

import torch

from .isaac.frames import HeadToF
from .isaac.task import DT, lift_bias
from .isaac.world import specification
from .odometry import LegOdometry
from .phase import PhaseClock, PhaseConfig
from .run import make_model


class Shadow:
    """One robot. Time is monotonic seconds in the same clock for IMU and exposure."""

    CLOCK_TOLERANCE_S = 0.005

    @classmethod
    def load(cls, path, goal, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = make_model(cfg, device)
        model.load_state_dict(checkpoint["model"])
        from .odom_runtime import attach_odom
        instance = cls(cfg, model, goal)
        attach_odom(instance.odom, checkpoint)
        return instance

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
        # Cover the full freshness window even at the shortest accepted sample interval.
        self.frames = deque(maxlen=math.ceil(self.camera.sensor.max_age / (DT - self.CLOCK_TOLERANCE_S)) + 2)
        # Diagnostic floor, not a calibrated hardware threshold. Count projected cells,
        # since an in-range pixel can still be outside the policy's field of view.
        cells = math.prod(self.camera.actor.grid.shape[-2:])
        self.min_visible_cells = cfg["camera"].get("min_visible_cells", math.ceil(0.01 * cells))
        if not isinstance(self.min_visible_cells, int) or not 1 <= self.min_visible_cells <= cells:
            raise ValueError(f"Expected min_visible_cells between 1 and {cells}")
        self.reset(goal)

    def _vector(self, data, length):
        v = torch.as_tensor(data, device=self.device, dtype=torch.float32)
        if v.shape != (length,) or not torch.isfinite(v).all():
            raise ValueError(f"Expected {length} finite measurements")
        return v

    @torch.no_grad()
    def reset(self, goal):
        self.fault = True
        self.command = self._vector(goal, 3)[None]
        self.last = self.home.new_zeros(1, 12)
        self.raw_action = self.last
        self.state = self.model.initial_state(1)
        if "pff" not in self.cfg:
            self.state = self.model.initial_actor_state(1)
        self.clock.reset(self.ids, phase=self.cfg["robot"]["initial_phase"])
        self.camera.restart()
        self.camera.reset(self.ids)
        self.odom.reset(self.ids)
        self.frames.clear()
        self.started = self.time = self.capture = self.moving = self.obs = None
        self.fault = False

    def _navigation_goal(self, goal):
        return goal

    def _act(self):
        return self.model.act(self.obs, self.state)

    @torch.no_grad()
    def step(self, now, gyro, gravity, q, dq, wheel, *, depth_z=None, exposure=None) -> torch.Tensor | None:
        """Return a diagnostic prediction in radians, never a hardware command.
        Feed projected gravity and body angular rate, actual joint angles and velocities,
        and two passive wheel rates. Omit both depth arguments between notifications.
        At startup, supply every 50 Hz sample. Until a post-reset exposure arrives,
        return None (no prediction) and buffer body poses without advancing the policy
        or phase. A pre-reset exposure still in transit is ignored during warm-up.
        Startup timeout, invalid data and runtime loss latch a fault until reset.
        """
        if self.fault:
            raise RuntimeError("Reset shadow state after a rejected sample")
        self.fault = True
        if not math.isfinite(now) or (
            self.time is not None and abs(now - self.time - DT) > self.CLOCK_TOLERANCE_S
        ):
            raise ValueError("Invalid 50 Hz control clock")
        if (depth_z is None) != (exposure is None):
            raise ValueError("Missing depth or exposure time")
        if self.started is None:
            self.started = now
        if self.capture is None and now - self.started > self.camera.sensor.max_age:
            raise ValueError("Timed out waiting for first head ToF")
        w, g, q, v, spin = [
            self._vector(a, k) for a, k in zip((gyro, gravity, q, dq, wheel), (3, 3, 12, 12, 2))
        ]
        if not 0.90 <= g.norm() <= 1.10:
            raise ValueError("Expected projected unit gravity")
        inp = torch.cat((w, g, q - self.home, 0.05 * v, 0.05 * spin, self.last[0]))[None]
        old = self.clock.observe()
        if "pff" in self.cfg:
            before = self.odom.snapshot()
        proprio, goal, body, camera = self.odom.measure(
            inp, old.stance, self.command, clock_phase=old.phase[:, :2], raw_action=self.raw_action
        )
        self.frames.append((now, body, camera))
        self.time = now
        if depth_z is not None:
            if (
                not math.isfinite(exposure)
                or not 0 <= now - exposure <= self.camera.sensor.max_age
                or (self.capture is not None and exposure <= self.capture)
            ):
                raise ValueError("Stale, future or out-of-order depth")
            depth = torch.as_tensor(depth_z, device=self.device, dtype=torch.float32)
            if depth.shape != (self.camera.height, self.camera.width):
                raise ValueError("Expected a valid 190x288 optical-Z image in metres")
            if exposure >= self.started:
                stamp, base, cam = min(self.frames, key=lambda row: abs(row[0] - exposure))
                if exposure < self.frames[0][0] or abs(stamp - exposure) > 0.0125:
                    raise ValueError("No body pose at exposure")
                grid = self.camera.raster(depth[None], cam, base, exposure)
                self.camera.actor.push(grid, base, exposure, self.ids == 0)
                self.capture = exposure
        if self.capture is None:
            self.fault = False
            return None
        if now - self.capture > self.camera.sensor.max_age:
            raise ValueError("No fresh head ToF")
        grid, timing = self.camera.actor.observe(body, now)
        if grid[:, 1].count_nonzero() < self.min_visible_cells:
            raise ValueError("Insufficient head ToF coverage in the policy grid")
        grid = self.camera.recall(body, now, grid, timing)
        phase = old if self.moving is None else self.clock.step(self.moving)
        goal = self._navigation_goal(goal)
        self.obs = {"proprio": proprio, "goal": goal, "phase": phase.features, "grid": grid, "timing": timing}
        self.moving = (goal[:, 2].expm1() > self.cfg["task"]["pos_tol_m"]) | (
            torch.atan2(goal[:, 4], goal[:, 3]).abs() > self.cfg["task"]["yaw_tol_rad"]
        )
        if "pff" in self.cfg:
            self.obs["estimated_step"] = self.odom.increment(before)
        if self.cfg.get("foothold_control") in ("locked", "spatial"):
            self.obs["odom_pose"] = self.odom.snapshot()
            if self.camera.memory is not None:
                candidates = self.model.placement.grid(proprio, goal)
                self.obs["foothold_map"] = torch.stack(self.camera.memory.query(body, now, candidates), -1)
        action, self.state = self._act()
        self.raw_action = action
        self.last = action.clamp(-1, 1)
        target = self.home + self.scale * self.last
        lift = self.cfg["robot"]["lift_bias_m"]
        if lift:
            target += lift_bias(self.clock.preview(self.moving).swing, lift)
        if not torch.isfinite(action).all() or not torch.isfinite(target).all():
            raise ValueError("Non-finite model output")
        self.fault = False
        return target[0].clamp(self.lo, self.hi)
