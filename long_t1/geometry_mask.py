"""Weight geometric supervision by the scene that produced each observation."""


def frame_mean(values, mask=None):
    """Reduce over T,B and all trailing channels, without CPU-sized gathers."""
    if mask is None:
        return values.mean()
    if values.shape[:2] != mask.shape:
        raise ValueError("Expected one scene flag per rollout tick and environment")
    per_frame = values.flatten(2).mean(-1) if values.ndim > 2 else values
    return per_frame.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
