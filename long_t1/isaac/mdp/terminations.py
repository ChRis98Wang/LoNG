"""Separate physical failures and bootstrapped goal/time truncations."""

from .state import task_state


def failure(env):
    return task_state(env).transition().failed


def success(env):
    return task_state(env).transition().success


def time_out(env):
    state = task_state(env).transition()
    return (env.episode_length_buf >= state.limit) & ~state.failed & ~state.success
