"""Optional per-rollout totals on the training stream.

CUDA event intervals include stream idle time and dependencies. Work on other
streams without a dependency is outside the measurement. CPU runs use wall time.
ToF is nested inside env.step, which also includes physics, rewards and resets.
"""

import os
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter_ns

import torch


class _Timer:
    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device) if torch.device(device).type == "cuda" else None
        self.spans = defaultdict(list)

    def _mark(self):
        if self.stream is None:
            return perf_counter_ns()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    @contextmanager
    def measure(self, name):
        start = self._mark()
        try:
            yield
        finally:
            self.spans[name].append((start, self._mark()))

    def metrics(self) -> dict[str, float]:
        """Read once after the training loop's existing post-collect synchronization."""
        result = {}
        for name, spans in self.spans.items():
            if self.stream is None:
                elapsed = sum(end - start for start, end in spans) / 1e6
            else:
                elapsed = sum(start.elapsed_time(end) for start, end in spans)
            result[f"profile_{name}_ms"] = round(elapsed, 3)
        return result


_current: ContextVar[_Timer | None] = ContextVar("long_rollout_timer", default=None)
_disabled = nullcontext()


@contextmanager
def profile_rollout(iteration: int, device):
    """Opt in with LONG_PROFILE_EVERY=N to measure iterations N, 2N, ..."""
    every = int(os.environ.get("LONG_PROFILE_EVERY") or 0)
    timer = _Timer(device) if every > 0 and iteration > 0 and iteration % every == 0 else None
    token = _current.set(timer)
    try:
        yield timer
    finally:
        _current.reset(token)


def section(name: str):
    """Allow nested Isaac Lab manager terms to participate without global hooks."""
    timer = _current.get()
    return _disabled if timer is None else timer.measure(name)
