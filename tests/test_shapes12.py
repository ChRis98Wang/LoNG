"""Exact geometry invariants for all curriculum densities, including both shifts."""

import numpy as np
import pytest

from long_t1.isaac.toy_shapes import fixed_parts
from long_t1.isaac.toy_world import BOOTSTRAP_SCENES, TOY_COUNTS, TOY_SCENES


@pytest.mark.parametrize("scene", BOOTSTRAP_SCENES)
def test_empty_stages(scene):
    boxes = fixed_parts(scene, 2026, 23)
    assert boxes.dtype == np.float32 and boxes.shape == (192, 5)
    assert not boxes.any()


@pytest.mark.parametrize(
    ("scene", "count"), list(zip(TOY_SCENES, TOY_COUNTS, strict=True))
)
def test_paired_toys_and_clearance(scene, count):
    for variant in range(12):
        boxes = fixed_parts(scene, 2026, variant)
        assert boxes.dtype == np.float32 and boxes.shape == (192, 5)
        assert not boxes[2 * count :].any()
        parts = boxes[: 2 * count].astype(np.float64)
        assert (parts[:, 2:4] > 0).all()
        assert ((parts[:, 4] >= 0.025) & (parts[:, 4] <= 0.067)).all()
        lo, hi = parts[:, :2] - parts[:, 2:4], parts[:, :2] + parts[:, 2:4]
        # Forward separation alone guarantees 55 cm of clearance around every
        # possible goal, even when its lateral position exactly matches a toy.
        assert lo[:, 0].min() - 0.05 >= 0.55
        assert hi[:, 0].max() + 0.05 <= 3.27 - 0.55
        assert max(hi[:, 1].max(), -lo[:, 1].min()) + 0.04 <= 0.55
        i, j = np.triu_indices(len(parts), k=1)
        pair = i // 2 == j // 2
        overlap = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
        assert (overlap[~pair].min(axis=1) < 0).all()
        assert (overlap[pair].min(axis=1) == 0).all()
        assert (overlap[pair].max(axis=1) > 0).all()
        # Every layout includes a step and at least one equal-height compound.
        same = parts[::2, 4] == parts[1::2, 4]
        assert same.any() and not same.all()
        assert (parts[::2, 2:4][same] != parts[1::2, 2:4][same]).any()


def test_distribution_and_identity():
    scene = "toy_l0_4"
    layouts = [fixed_parts(scene, 2026, i)[:8] for i in range(32)]
    np.testing.assert_array_equal(layouts[5], fixed_parts(scene, 2026, 5)[:8])
    for other in (layouts[6], fixed_parts(scene, 2027, 5)[:8]):
        assert not np.array_equal(other[:, :2], layouts[5][:, :2])
        assert not np.array_equal(other[:, 2:4], layouts[5][:, 2:4])
        assert not np.array_equal(other[:, 4], layouts[5][:, 4])
    directions = set()
    for boxes in layouts:
        low = boxes[:, :2] - boxes[:, 2:4]
        high = boxes[:, :2] + boxes[:, 2:4]
        assert low[:, 0].min() > 0.85
        assert low[:, 0].min() < 1.30 and high[:, 0].max() > 2
        for y in (-0.166, 0.166):
            assert ((low[:, 1] < y) & (high[:, 1] > y)).any()
        for a, b in zip(boxes[::2], boxes[1::2], strict=True):
            delta = b[:2] - a[:2]
            axis = int(np.argmax(np.abs(delta)))
            directions.add((axis, np.sign(delta[axis])))
    assert len(directions) == 4


def test_reject_ambiguous_requests():
    with pytest.raises(ValueError):
        fixed_parts("curriculum", 0, 1)
    with pytest.raises(ValueError):
        fixed_parts("toy_l0_4", 0, -1)
