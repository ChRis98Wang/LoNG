"""One-lane replay bridges. Training never instantiates these adapters."""

import math
import os
import select
from collections import deque

import torch

from .isaac.task import DT, goal_features
from .odom_runtime import rotate_xy


class DeliveredDepth:
    """Tap noisy Z frames at exposure, reveal a frame only after FrameBuffer delivery."""

    def __init__(self, camera):
        self.frames = deque(
            maxlen=3 + math.ceil(max(camera.max_lag, camera.sensor.max_age / DT) / 5)
        )
        camera.play_depth = self

    def reset(self):
        self.frames.clear()

    def capture(self, tick, depth):
        if depth.shape != (1, 190, 288):
            raise ValueError("Play expects a single axial 288x190 ToF camera")
        self.frames.append((tick, depth[0].detach().clone()))

    def read(self, camera):
        stamp = float(camera.actor.stamp[0])
        age = float(camera._now) - stamp
        if not math.isfinite(stamp) or not 0 <= age <= camera.sensor.max_age:
            return None, None
        for tick, frame in reversed(self.frames):
            if tick == round(stamp / DT):
                return frame.cpu().numpy(), age
        return None, None


class StreamReader:
    """Non-blocking Linux stdin pipe. Each complete line is t_s,x_m,y_m[,quality]."""

    def __init__(self, fd):
        self.fd = fd
        self.pending = b""
        self.dropped = 0
        self.eof = False

    def poll(self, sensor):
        if self.eof or not select.select([self.fd], [], [], 0)[0]:
            return
        data = os.read(self.fd, 65536)
        self.eof = not data
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()
        if self.eof and self.pending:
            lines.append(self.pending)
            self.pending = b""
        if len(self.pending) > 4096:
            raise ValueError("Overlong UWB packet. Expected one CSV row per line")
        for row in lines:
            fields = row.strip().split(b",")
            if len(fields) not in (3, 4) or not sensor.push(*fields):
                self.dropped += 1


class PlayNavigation:
    """Apply optional UWB as map→odom translation for goal guidance only.

    The local map, historical foot locks and velocity never jump when a fix arrives.
    Only the explicitly simulated source reads the simulated position.
    """

    def __init__(self, sensor, reader=None):
        self.sensor = sensor
        self.reader = reader
        self.trail = deque(maxlen=1800)
        self.tick = -1
        self.offset = None

    @torch.no_grad()
    def goal(self, odom, command, original, position, ids):
        if len(command) != 1:
            raise ValueError("play navigation requires one environment")
        if ids is not None:
            if ids.numel() == 0:
                return original
            self.tick = -1
            self.trail.clear()
            self.sensor.reset()
            self.offset = command.new_zeros(2)
        self.tick += 1
        if self.reader is not None:
            self.reader.poll(self.sensor)
        xy = odom.pose[0, :2] + self.offset
        sample = position[0, :2].tolist() if self.sensor.mode == "sim" else None
        self.fix = self.sensor.step(self.tick * DT, xy.tolist(), sample)
        self.offset += xy.new_tensor(self.fix.correction)
        self.pose = odom.snapshot()[0]
        self.pose[:2] += self.offset
        self.trail.append(self.pose[:2].tolist())
        if self.sensor.gain == 0 or self.sensor.mode == "off":
            return original
        delta = command[:, :2] - self.pose[:2]
        return goal_features(
            rotate_xy(delta, -self.pose[2]), command[:, 2] - self.pose[2]
        )
