"""V25 corruption and exposure queue now use the batched head-camera implementation."""

from .frames import HeadToF as V25TensorToF

__all__ = ["V25TensorToF"]
