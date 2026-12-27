"""Small subset of the CLI grid, spanning the 256-row chunk boundary."""

import torch

from scripts.check_knee_geometry import scan_rear


def test_identical_rear_scan_grid_and_independent_axle_check():
    x_mm = torch.tensor([1350, 1500, 1800, 2250])
    old = scan_rear(x_mm=x_mm)
    leg = scan_rear(whole_leg=True, x_mm=x_mm)
    assert old["opportunities"] == leg["opportunities"] == 8 * 4 * 9 * 2
    assert old["accepted"] == 573 and old["axle_overlap"] == 27
    assert leg["accepted"] == 561 and leg["axle_overlap"] == 0
    assert leg["per_leg"] == [(285, 0), (276, 0)]


def test_link_reward_observes_both_v18_near_misses():
    from scripts.check_knee_geometry import CASES, check_pose

    for case in CASES:
        original = check_pose(*case)
        leg = check_pose(*case, whole_leg=True)
        assert original[3] > 20
        assert 0 <= leg[3] < 5
        assert original[4] == leg[4] and leg[4]
