"""Compatibility API backed by the same geometry as the Isaac task."""

from .task import BUDGET_S as PURE_BUDGET_S
from .terrain import SCENES as PURE_SCENES, _toy_layout, layout, sample_goal as pure_sample_goal

__all__ = ["PURE_SCENES", "PURE_BUDGET_S", "pure_layout", "pure_sample_goal"]


def pure_layout(name, seed, toy_count=32):
    return _toy_layout(seed, count=toy_count) if name == "toy" else layout(name, seed)
