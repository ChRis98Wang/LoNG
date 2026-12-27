import numpy as np
import pytest

from long_t1.toy_overlay import render_course

GOAL = (3.27, 0, 0)
POSE = (0, 0, 0)
FEET = np.array([[0.23, 0.2], [0.23, -0.2], [-0.23, 0.2], [-0.23, -0.2]])
TOYS = np.array([[0.4, 0.1, 0.04, 0.04, 0.05], [2.7, -0.25, 0.04, 0.04, 0.05]])


@pytest.mark.parametrize("size", [(800, 190), (480, 370)])
def test_coverage_and_contacts(size):
    def frame(boxes, **kwargs):
        img = render_course(boxes, GOAL, POSE, FEET, size=size, **kwargs)
        assert img.size == size and img.mode == "RGB"
        return np.asarray(img)

    boxes = np.vstack((TOYS[0], np.zeros(5), TOYS[1]))
    base = frame(TOYS)
    np.testing.assert_array_equal(base, frame(boxes))
    np.testing.assert_array_equal(base, frame(boxes, touching={2}))
    assert not np.array_equal(base, frame(TOYS[:1]))
    assert not np.array_equal(base, frame([]))
    marked = frame(boxes, touching={1})
    assert ((marked == [255, 53, 92]).all(2)[30:]).any()
    locks = np.full_like(FEET, np.nan)
    np.testing.assert_array_equal(base, frame(boxes, locks=locks))
    locks[0] = (0.32, 0.18)
    assert not np.array_equal(base, frame(boxes, locks=locks))
    np.testing.assert_array_equal(base, frame(TOYS))


def test_unknown_poses_and_empty_map():
    assert render_course([], None, None, None).size == (800, 190)
    assert render_course(TOYS, GOAL, POSE, None).size == (800, 190)
