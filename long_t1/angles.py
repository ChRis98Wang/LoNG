"""Angle decoding shared by training, replay and the exported actor."""

import math

import torch
from torch import Tensor


def safe_atan2(y: Tensor, x: Tensor) -> Tensor:
    """Decode a phase or tilt in radians. A zero vector has angle zero.

    The legacy ONNX exporter lowers atan2 into atan(y / x) and quadrant
    corrections. Guard the denominator *before* that division so even eager
    execution of unselected Where branches is finite at a stopped clock.
    """
    vertical = x == 0
    angle = torch.atan2(y, torch.where(vertical, torch.ones_like(x), x))
    return torch.where(vertical, torch.sign(y) * (math.pi / 2), angle)
