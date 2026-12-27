"""CPU contract for the shared Newton / ToF / target coordinate frames."""

import numpy as np
import pytest
import torch

from long_t1.isaac.foothold import HeightIndex
from long_t1.isaac.layout_bank import EpisodeLayouts, physical_courses
from long_t1.isaac.placement_labels import PlacementLabels
from long_t1.isaac.toy_shapes import fixed_parts
from long_t1.isaac.toy_world import TOY_COUNTS, TOY_SCENES


def test_physical_alignment_and_independent_resets():
    n = 10
    key = "staged_curriculum"
    y, data, size = physical_courses(key, 2026, random_shapes=True)
    assert data.shape == (size, 192, 5)
    rng = torch.Generator().manual_seed(7373)
    offsets = torch.zeros(size, 3)
    offsets[:, 1] = torch.tensor(y)
    bank = torch.tensor(data)
    height = HeightIndex(bank, "cpu")
    ids = torch.arange(n)
    layout = EpisodeLayouts(n, "cpu", key)
    origin = torch.zeros(n, 3)
    base = torch.randn_like(origin)
    boxes = torch.zeros(n, 192, 5)

    def place(ids, level):
        layout.place(ids, level, rng, origin, base, offsets, boxes, bank)

    place(ids, 12)
    assert not boxes.any() and not layout.shift.any()
    for level, count in enumerate(TOY_COUNTS):
        place(ids, level)
        assert (boxes[..., 4] > 0).sum() == n * count * 2
        before = boxes.clone()
        variant = layout.variants.clone()
        place(ids[::2], level)
        assert (variant[::2] != layout.variants[::2]).all()
        torch.testing.assert_close(before[1::2], boxes[1::2])
        xyz = boxes[:, : 2 * count, :2] + origin[:, None, :2]
        expected = (
            bank[layout.rows, : 2 * count, :2]
            + (base + offsets[layout.rows])[:, None, :2]
        )
        torch.testing.assert_close(xyz, expected, atol=5e-5, rtol=0)
        query = layout.query_xy(boxes[:, : 2 * count, :2])
        torch.testing.assert_close(
            height.height(layout.rows, query), boxes[:, : 2 * count, 4]
        )
        variant = int(layout.variants[0])
        np.testing.assert_array_equal(
            data[layout.rows[0]], fixed_parts(TOY_SCENES[level], 2026, variant)
        )
    place(ids[:1], 14)
    assert not boxes[0].any() and boxes[1].any()
    assert layout.variants[0] == -1


def test_shifted_footprint_labels_and_pinning():
    key = "toy_l0_4"
    _, data, size = physical_courses(key, 3029, random_shapes=True, variant=17)
    assert size == 1
    np.testing.assert_array_equal(data[0], fixed_parts(key, 3029, 17))
    labels = PlacementLabels(torch.tensor(data), "cpu", "swing")
    layout = EpisodeLayouts(2, "cpu", key, 17)
    layout.reset(torch.arange(2), 0, torch.Generator())
    assert (layout.variants == 17).all() and not layout.shift.any()
    layout.shift[1] = torch.tensor([0.047, -0.03, 0])
    target = torch.tensor(data[0, 0, :2])
    positions = torch.zeros(2, 3)
    positions[:, :2] = target
    feet = positions[:, None, :].expand(-1, 4, -1)
    label_pos, label_feet = layout.label_inputs(
        positions + layout.shift, feet + layout.shift[:, None]
    )
    out = labels(
        layout.rows, label_pos, torch.zeros(2), label_feet, torch.zeros(2, 4, 25, 2)
    )
    assert (out[..., 1] < 0).all()
    torch.testing.assert_close(out[0], out[1], atol=1e-5, rtol=0)


def test_random_play_cli():
    from long_t1.isaac.play import parse

    a = parse(["--checkpoint", "none", "--backend", "mujoco", "--layout-variant", "0"])
    assert a.random_shapes is True and a.layout_variant == 0
    with pytest.raises(SystemExit):
        parse(["--checkpoint", "none", "--no-random-shapes", "--layout-variant", "1"])
