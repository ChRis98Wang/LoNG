"""Raw, upright tof_main display shared by both native players."""

import numpy as np


def gray_frame(depth, sensor):
    """Map valid optical Z linearly from white to dark grey. Missing pixels are black."""
    pixels = np.zeros((190, 288), dtype=np.uint8)
    if depth is None:
        return pixels
    z = np.asarray(depth, dtype=np.float32)
    if z.shape != pixels.shape:
        raise ValueError("Expected one 288x190 tof_main image")
    lo, hi = sensor.min_depth, sensor.max_depth
    valid = np.isfinite(z) & (z > 0) & (z >= lo) & (z <= hi)
    pixels[valid] = np.rint(255 - 239 * (z[valid] - lo) / (hi - lo))
    return pixels
