"""Pin the footprint-only baseline for comparison with future whole-leg labels."""

import pytest

from scripts.check_knee_geometry import CASES, check_pose


@pytest.mark.parametrize(
    "case,expected_gap,shape,part,depth",
    [
        (CASES[0], 24.0, "FR_knee_0", 7, 2.12),
        (CASES[1], 65.0, "RL_knee_1", 0, 3.44),
    ],
)
def test_foot_only_labels_can_miss_knee_collisions(
    case, expected_gap, shape, part, depth
):
    probability, gap, swing, reward_gap, contacts = check_pose(*case)
    assert probability == swing == 0.0
    assert gap == pytest.approx(expected_gap, abs=0.05)
    assert reward_gap == pytest.approx(expected_gap, abs=0.05)
    assert set(contacts) == {(shape, part)}
    assert contacts[shape, part] == pytest.approx(depth, abs=0.1)


def test_rear_scan_and_initial_command_are_distinct_from_a_rollout():
    from scripts.check_knee_geometry import home_gain, scan_rear

    stats = scan_rear()
    assert stats["accepted"] == 30226 and stats["right_first"] == 7
    assert stats["axle_overlap"] == 1832 and stats["other_candidate"] == 1626
    x, y = home_gain()
    assert x == pytest.approx([15.8, 15.8, 15.3, 15.3], abs=0.1)
    assert y == pytest.approx([13.4, 13.3, 12.2, 12.0], abs=0.1)
