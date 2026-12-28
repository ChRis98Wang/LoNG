"""Sensor-only odometry. Never reads simulator poses or contact labels."""

import math

import torch

from .gru_odom import ResidualOdomGRU
from .isaac.task import DT

SCHEMA = "t1-gru-local-v1"
FMN_SCHEMA = "fmn-lt-gru-v1"


# T1's nominal trot rate. Unlike the locomotion gate, the odometer clock
# advances at every control tick, including standing and parking.
FMN_CLOCK_HZ = 1.65


def fmn_features(sensors, clock_phase, raw_action, mean_dq):
    """Map T1 sensor readings to configs/stones/fgn.yaml actor_obs.

    clock_phase contains left/right cycles, mean_dq is measured in rad/s.
    The network masks the camera features. A zero-second waiting task maps
    to -1 under the upstream signed logarithmic wait_time encoding.
    """
    angle = math.tau * clock_phase
    return torch.cat(
        (
            sensors[..., :6],
            3.0 * sensors[..., 6:18],
            0.3 * mean_dq,
            raw_action,
            angle.sin(),
            angle.cos(),
            -torch.ones_like(angle[..., :1]),
        ),
        -1,
    ).clamp(-10.0, 10.0)


def rotate_xy(xy, yaw):
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y), -1)


class OdomRuntime:
    """One state per robot. No optimizer or privileged inputs on this path."""

    def __init__(self, model, n, gain, schema=SCHEMA):
        if schema not in (SCHEMA, FMN_SCHEMA):
            raise ValueError("Unknown GRU odometry schema")
        self.schema = schema
        self.replaces_step = schema == FMN_SCHEMA
        self.model = model
        self.hidden = model.initial_state(n)
        if self.replaces_step:
            self.before = self.hidden.clone()
            self.q_old = self.hidden.new_zeros(n, 12)
            self.q_previous = self.hidden.new_zeros(n, 12)
            self.clock_origin = self.hidden.new_zeros(n, 2)
            self.clock_tick = self.hidden.new_full((n, 1), -1)
        self.gain = gain
        self.last_features = None
        self.last_analytic = None
        # Only the joint trainer may defer recurrence to its supervised replay.
        self.defer_shadow = False
        self.episode_gain = self.next_gain = None

    @property
    def gain(self):
        return self._gain

    @gain.setter
    def gain(self, value):
        if self.replaces_step and value not in (0, 1):
            raise ValueError("FMN odometry gain must be 0 (shadow) or 1 (independent)")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Odometry gain must be in [0,1]")
        self._gain = float(value)

    def reset(self, ids):
        self.hidden[:, ids] = 0
        if self.replaces_step:
            self.clock_tick[ids] = -1
        if self.next_gain is not None:
            self.episode_gain[ids] = self.next_gain[ids]

    @torch.no_grad()
    def prime(self, ids, sensors, clock_phase, raw_action):
        """Consume the reset observation once. There is no preceding movement."""
        if clock_phase is None or clock_phase.shape != (len(sensors), 2):
            raise ValueError("FMN requires clock_phase [B, 2] in FL, FR order")
        q = sensors[ids, 6:18]
        self.q_old[ids] = q
        self.q_previous[ids] = q
        self.clock_origin[ids] = clock_phase[ids]
        self.clock_tick[ids] = 0
        if raw_action is None or raw_action.shape != (len(sensors), 12):
            raise ValueError("FMN requires the pre-clipping raw_action [B, 12]")
        features = fmn_features(
            sensors[ids], clock_phase[ids], raw_action[ids], torch.zeros_like(q)
        )
        if self.last_features is None:
            self.last_features = features.new_zeros(len(sensors), features.size(-1))
            self.last_analytic = features.new_zeros(len(sensors), 3)
        self.last_features[ids] = features
        self.last_analytic[ids] = 0
        self.before[:, ids] = 0
        if features.shape[0] and not (self.defer_shadow and self.gain == 0):
            _, self.hidden[:, ids] = self.model.step(features, self.hidden[:, ids])

    def _observe_fmn(self, sensors, clock_phase, raw_action):
        if clock_phase is None or clock_phase.shape != (len(sensors), 2):
            raise ValueError("FMN requires clock_phase [B, 2] in FL, FR order")
        if raw_action is None or raw_action.shape != (len(sensors), 12):
            raise ValueError("FMN requires the pre-clipping raw_action [B, 12]")
        # Manager resets call prime() for just the reset lanes. MuJoCo and
        # sensor replay open with an ordinary measurement at time zero.
        self.clock_tick.add_(1)
        first = self.clock_tick == 0
        self.clock_origin = torch.where(first, clock_phase, self.clock_origin)
        phase = (self.clock_origin + self.clock_tick * (DT * FMN_CLOCK_HZ)).remainder(
            1.0
        )
        # Upstream joint_velocity_mean.value: two control intervals of
        # encoder displacement, not a moving average of instantaneous dq.
        q = sensors[:, 6:18]
        speed = ((q - self.q_old) / (2 * DT)).masked_fill(first, 0)
        self.q_old = torch.where(first, q, self.q_previous)
        self.q_previous.copy_(q)
        return fmn_features(sensors, phase, raw_action, speed)

    @torch.no_grad()
    def correct(
        self,
        sensors,
        stance,
        previous_yaw,
        displacement,
        dyaw,
        active,
        *,
        clock_phase=None,
        raw_action=None,
    ):
        """Return lane-frame dxy and dyaw, either a full FMN step or a legacy residual."""
        analytic = rotate_xy(displacement[:, :2], -previous_yaw)
        if self.replaces_step:
            if self.episode_gain is not None or self.next_gain is not None:
                raise ValueError("FMN odometry does not support mixed episode gains")
            # Store the baseline separately for the supervisor, never as GRU input.
            self.last_analytic = torch.cat((analytic, dyaw[:, None]), -1)
            self.last_features = self._observe_fmn(sensors, clock_phase, raw_action)
        else:
            self.last_features = torch.cat(
                (sensors, stance, analytic, dyaw[:, None]), -1
            )
            self.last_analytic = self.last_features[:, -3:]
        if self.defer_shadow and self.gain == 0:
            return None
        if self.replaces_step:
            self.before = self.hidden
        change, hidden = self.model.step(self.last_features, self.hidden)
        # On a normal t0 read the two recurrent branches still consume their
        # starting observation, exactly as prime() does for a Manager reset.
        self.hidden = (
            hidden
            if self.replaces_step
            else hidden.masked_fill(~active[None, :, None], 0)
        )
        if self.episode_gain is None and self.gain == 0:
            return None
        if self.replaces_step:
            # FMN tracks the fixed start in the robot frame: T' = step^-1 T I.
            # LegOdometry stores T^-1, so its update is simply T^-1 step.
            # The final three columns are the fixed reference's zero increment.
            step = change[:, :3].masked_fill(~active[:, None], 0)
            return rotate_xy(step[:, :2], previous_yaw), step[:, 2]
        gain = self.gain if self.episode_gain is None else self.episode_gain[:, None]
        change = (change * gain).masked_fill(~active[:, None], 0)
        return rotate_xy(change[:, :2], previous_yaw), change[:, 2]


def attach_odom(odom, checkpoint, *, gain=None, create=False, schema=None):
    """Load independently from the policy. Legacy snapshots stay analytic."""
    if checkpoint is None:
        if not create or gain not in (None, 0.0):
            raise ValueError("An untrained GRU must start at gain zero")
        checkpoint = {"config": {}}
    meta = checkpoint["config"].get("gru_odom")
    saved = checkpoint.get("gru_odom")
    if (meta is None) != (saved is None):
        raise ValueError("Incomplete GRU odometry checkpoint")
    if meta is None and not create:
        if gain is not None:
            raise ValueError("No GRU weights in this checkpoint")
        return None
    if schema is None:
        schema = SCHEMA if meta is None else meta.get("schema")
    if schema not in (SCHEMA, FMN_SCHEMA):
        raise ValueError("Unknown GRU odometry schema")
    if meta is not None and meta.get("schema") != schema:
        raise ValueError("GRU odometry schema mismatch")
    if meta is None and schema == FMN_SCHEMA and gain not in (None, 0):
        raise ValueError("An untrained GRU must start at gain zero")
    # Never shift the policy sampler's random stream as a side effect of loading.
    with torch.random.fork_rng(devices=[]):
        if schema == FMN_SCHEMA:
            from .fmn_odom import FmnOdomGRU

            model = FmnOdomGRU()
        else:
            model = ResidualOdomGRU()
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite odometry weights")
    model.to(odom.pose.device).eval()
    if gain is None:
        gain = 0.0 if meta is None else meta["gain"]
    odom.corrector = OdomRuntime(model, len(odom.pose), gain, schema)
    return odom.corrector
