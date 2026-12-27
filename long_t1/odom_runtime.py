"""Optional sensor-only residual odometry. Never reads simulator poses or contact labels."""

import math

import torch

from .gru_odom import ResidualOdomGRU

SCHEMA = "t1-gru-local-v1"


def rotate_xy(xy, yaw):
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y), -1)


class OdomRuntime:
    """One state per robot. No optimizer or privileged inputs on this path."""

    def __init__(self, model, n, gain):
        self.model = model
        self.hidden = model.initial_state(n)
        self.gain = gain
        self.last_features = None
        # Only the joint trainer may defer recurrence to its supervised replay.
        self.defer_shadow = False
        self.episode_gain = self.next_gain = None

    @property
    def gain(self):
        return self._gain

    @gain.setter
    def gain(self, value):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Odometry gain must be in [0,1]")
        self._gain = float(value)

    def reset(self, ids):
        self.hidden[:, ids] = 0
        if self.next_gain is not None:
            self.episode_gain[ids] = self.next_gain[ids]

    @torch.no_grad()
    def correct(self, sensors, stance, previous_yaw, displacement, dyaw, active):
        analytic = rotate_xy(displacement[:, :2], -previous_yaw)
        features = torch.cat((sensors, stance, analytic, dyaw[:, None]), -1).detach()
        self.last_features = features
        if self.defer_shadow and self.gain == 0:
            return None
        change, hidden = self.model.step(features, self.hidden)
        self.hidden = hidden.masked_fill(~active[None, :, None], 0)
        if self.episode_gain is None and self.gain == 0:
            return None
        gain = self.gain if self.episode_gain is None else self.episode_gain[:, None]
        change = (change * gain).masked_fill(~active[:, None], 0)
        return rotate_xy(change[:, :2], previous_yaw), change[:, 2]


def attach_odom(odom, checkpoint, *, gain=None, create=False):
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
    if meta is not None and meta.get("schema") != SCHEMA:
        raise ValueError("Unknown GRU odometry schema")
    # Never shift the policy sampler's random stream as a side effect of loading.
    with torch.random.fork_rng(devices=[]):
        model = ResidualOdomGRU()
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite odometry weights")
    model.to(odom.pose.device).eval()
    if gain is None:
        gain = 0.0 if meta is None else meta["gain"]
    odom.corrector = OdomRuntime(model, len(odom.pose), gain)
    return odom.corrector
