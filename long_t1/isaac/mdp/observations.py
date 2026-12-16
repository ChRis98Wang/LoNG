"""Independent dictionary fields for the recurrent policy and its critics."""

from .state import task_state


def snapshot(env, key: str):
    return task_state(env).observation(key)
