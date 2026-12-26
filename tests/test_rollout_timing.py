"""Timing must never synchronize each simulation tick or change unprofiled runs."""

import pytest

from long_t1 import rollout_timing as timing


def test_disabled_and_skipped_iterations_do_not_touch_cuda(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("accessed the CUDA runtime on an unprofiled iteration")

    monkeypatch.setattr(timing.torch.cuda, "current_stream", unexpected)
    monkeypatch.delenv("LONG_PROFILE_EVERY", raising=False)
    for every in (None, "0", "3"):
        if every is not None:
            monkeypatch.setenv("LONG_PROFILE_EVERY", every)
        with timing.profile_rollout(2, "cuda:0") as timer:
            assert timer is None
            with timing.section("policy"):
                pass


def test_cpu_nested_aggregate_and_cleanup(monkeypatch):
    monkeypatch.setenv("LONG_PROFILE_EVERY", "2")
    ticks = iter(t * 1_000_000 for t in (0, 1, 2, 3, 5, 9, 10, 12))
    monkeypatch.setattr(timing, "perf_counter_ns", lambda: next(ticks))
    with timing.profile_rollout(4, "cpu") as timer:
        with timing.section("policy"):
            pass
        with timing.section("env"), timing.section("tof"):
            pass
        with timing.section("policy"):
            pass
    with timing.section("env"):
        pass  # Out of scope, so it must not consume another clock value.
    assert timer.metrics() == {"profile_policy_ms": 3, "profile_env_ms": 7, "profile_tof_ms": 2}


def test_cuda_intervals_read_only_after_rollout(monkeypatch):
    monkeypatch.setenv("LONG_PROFILE_EVERY", "1")
    recorded = []
    ready = False

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            assert stream == "cuda:2"
            self.tick = len(recorded)
            recorded.append(self)

        def elapsed_time(self, end):
            assert ready
            return 0.5 * (end.tick - self.tick)

    monkeypatch.setattr(timing.torch.cuda, "Event", Event)
    monkeypatch.setattr(timing.torch.cuda, "current_stream", str)
    monkeypatch.setattr(timing.torch.cuda, "synchronize", lambda *_: pytest.fail("per-tick sync"))
    with timing.profile_rollout(1, "cuda:2") as timer:
        for _ in range(4):
            with timing.section("env"):
                pass
    assert len(recorded) == 8
    ready = True
    assert timer.metrics() == {"profile_env_ms": 2}
