"""Sparse Newton and paired knee diagnostics on CPU without a desktop."""

from pathlib import Path

import numpy as np
import pytest
import torch


def test_pair_history_excludes_floor_and_preserves_ambiguity():
    wp = pytest.importorskip("warp")
    from long_t1.isaac.contact_pairs import _advance, _partners

    device = "cpu"
    history = wp.full((3, 6), -1, dtype=wp.int32, device=device)

    def ints(values):
        return wp.array(values, dtype=wp.int32, device=device)

    # Dynamic shape 0 maps to row 2, 1 to 0, 2 to 1. Shape 3 is floor.
    # Two contributions on shape 4 are unique, distinct partners 4/5 are not.
    a = [0, 0, 4, 4, 1, 2, 2, 2]
    b = [3, 4, 0, 1, 5, 3, 4, 5]
    wrenches = np.zeros((len(a), 6), dtype=np.float32)
    wrenches[:, 2] = 10.0
    wrenches[6, :3] = [3.0, 0.0, 0.0]  # tangential only
    wp.launch(
        _partners,
        dim=len(a),
        inputs=[
            ints([len(a) - 1]),  # padded row 7 must not be counted
            ints(a),
            ints(b),
            wp.array([[0.0, 0.0, 1.0]] * len(a), dtype=wp.vec3, device=device),
            wp.array(wrenches, dtype=wp.spatial_vector, device=device),
            ints([0, 1, 2, -1, -1, -1]),
            ints([2, 0, 1]),
            ints([3, 3, 3]),
            history,
        ],
        device=device,
    )
    wp.launch(_advance, dim=6, inputs=[history], device=device)
    assert history.numpy().tolist() == [[-1] * 6, [-2, -1, 4, 1, -1, 0], [-1] * 6]


@pytest.mark.parametrize("knee_ab", [False, True], ids=["strict", "recovery"])
def test_newton_l0_pair_ids_follow_normal_history(monkeypatch, knee_ab):
    pytest.importorskip("isaaclab")
    from long_t1.isaac import toy_train
    from long_t1.isaac.env import rotate
    from long_t1.isaac.toy_register import launch_toy
    from long_t1.run import setup

    monkeypatch.setenv("LONG_CONTACT_PAIRS", "1")
    source = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(source))
    cfg["train"].update(device="cpu", num_envs=2)
    cfg["toy"]["scene"].update(name="toy_l0_4", random_shapes=True, layout_variant=0)
    if knee_ab:
        cfg["isaac"]["knee_ab"] = True
    setup("cpu", 1, 19)
    with launch_toy(cfg, 19) as env:
        env.reset()
        s = env.command_manager.get_term("goal").state
        trace = s.toy_audit.contacts.pairs
        # Controlled contact probe: start only clone 0 with FL on the tallest part.
        ids = torch.tensor([0])
        pose = s._robot.data.root_link_pose_w.torch[ids].clone()
        i = int(s.boxes[0, :, 4].argmax())
        pose[:, :2] += s.boxes[0, i, :2] - s.foot_pos[0, 0, :2]
        pose[:, 2] += s.boxes[0, i, 4] - 0.012
        s._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.sim.forward()
        env.step(torch.zeros(2, 12))
        h = trace.history()
        d = s._contact_sensor.data
        residual = (
            d.net_normal_forces_w_history.torch
            - d.normal_force_matrix_w_history.torch.sum(3)
        )
        assert h.shape == residual.shape[:-1]
        active = residual.norm(dim=-1) > 0.5
        assert active[0, :, s.soles[0]].any() and not active[1].any()
        assert (h[1] == -1).all()
        assert (h[active] >= 0).all()
        shape_id = int(h[0, :, s.soles[0]].max())
        assert f"/Obstacle_0_{i}/" in trace.describe(shape_id, 0)
        assert trace.describe(shape_id, 1) is None
        assert trace.describe(-2, 0) is None

        # Force an upright rear housing collision. The T1 asset puts a 40 mm
        # radius housing on the knee rigid body, next to the rear wheel.
        env.reset()
        pose = s._robot.data.root_link_pose_w.torch[ids].clone()
        knee = s._robot.body_names.index("RL_KNEE_Link")
        link = s._robot.data.body_link_pose_w.torch[ids, knee]
        center = link[:, :3] + rotate(
            link[:, 3:], torch.tensor([[0.0, -0.015, -0.245]])
        )
        center -= s.origin[ids]
        i = int(s.boxes[0, :, 4].argmax())
        box = s.boxes[0, i]
        pose[:, :2] += box[:2] - center[:, :2]
        pose[:, 1] += box[3] - 0.002
        pose[:, 2] += box[4] + 0.040 - 0.020 - center[:, 2]
        s._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.sim.forward()
        _, _, terminated, truncated, info = env.step(torch.zeros(2, 12))
        assert terminated.tolist() == [not knee_ab, False]
        assert not truncated.any()
        if knee_ab:
            # A records the strict cutoff. B must still pay the collision cost
            # and lose clean-finish eligibility even though it keeps moving.
            assert not info["episodes"]
            assert s.signals.peak[0] > 60 and s.signals.step_pen[0] > 0
            assert s.signals.events.tolist() == [1, 0]
            assert s.signals.eligible.tolist() == [False, True]
            s.limit[:] = 2
            _, _, terminated, truncated, info = env.step(torch.zeros(2, 12))
            assert (terminated | truncated).all()
            results = {r["env"]: r for r in info["episodes"]}
            assert results.keys() == {0, 1}
            assert results[1].get("knee_recovery") is None
            assert results[1].get("knee_baseline") is None
            continued = results[0]
            assert continued["duration_s"] == pytest.approx(0.04)
            assert not continued["light_touch_ok"] and not continued["zero_collision"]
            row = continued["knee_baseline"]
            assert row["reason"] == "failure" and row["duration_s"] == pytest.approx(
                0.02
            )
            recovery = continued["knee_recovery"]
            assert recovery["cost"] > 0
            assert not recovery["recovered"]
            assert recovery["first"] == row["nonfoot_triggers"][0]
        else:
            (row,) = info["episodes"]
        assert row["failure_causes"] == ["nonfoot_contact"]
        event = row["nonfoot_triggers"][0]
        assert event["link"] == "RL_KNEE_Link" and event["object"] == "toy"
        assert "RL_knee_1" in event["robot_shape_path"]
        assert "same_leg_foot_peak_n" in event
        assert f"/Obstacle_0_{i}/" in event["partner_path"]
        assert event["force_n"] > event["threshold_n"]
        assert event["time_s"] <= event["peak_time_s"]
        observed = continued if knee_ab else row
        assert event["partner_path"] == observed["first_toy_contact"]["partner_path"]
        if knee_ab:
            # Both rows auto-reset. No shadow or recovery history may leak
            # into either clone's next episode.
            s.limit[:] = 1
            *_, info = env.step(torch.zeros(2, 12))
            assert len(info["episodes"]) == 2
            for result in info["episodes"]:
                assert result.get("knee_recovery") is None
                assert result.get("knee_baseline") is None
        trace.close()


def test_home_lattice_omits_the_rear_axle_housing(monkeypatch):
    """A constructed counterexample, not a rollout under a trained policy."""
    pytest.importorskip("isaaclab")
    from long_t1.isaac import toy_train
    from long_t1.isaac.env import rotate
    from long_t1.isaac.placement_labels import PlacementLabels
    from long_t1.isaac.toy_register import launch_toy
    from long_t1.placement import Lattice
    from long_t1.run import setup

    monkeypatch.setenv("LONG_CONTACT_PAIRS", "1")
    source = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(source))
    cfg["train"].update(device="cpu", num_envs=2)
    cfg["toy"]["scene"].update(
        name="toy_l0_4", layout_seed=2026, random_shapes=True, layout_variant=0
    )
    cfg["isaac"]["evaluation_dr"] = "clean"
    setup("cpu", 1, 19)
    with launch_toy(cfg, 19) as env:
        env.reset()
        s = env.command_manager.get_term("goal").state
        ids = torch.tensor([0])
        pose = s._robot.data.root_link_pose_w.torch[ids].clone()
        link = s._robot.body_names.index("RL_KNEE_Link")
        knee = s._robot.data.body_link_pose_w.torch[ids, link]
        center = (
            knee[:, :3]
            + rotate(knee[:, 3:], torch.tensor([[0.0, -0.015, -0.245]]))
            - s.origin[ids]
        )
        # Align axle 5 mm inside the +Y edge of L0 part 4, with 21 mm vertical overlap.
        box = s.boxes[0, 4]
        pose[:, :2] += box[:2] - center[:, :2]
        pose[:, 1] += box[3] - 0.005
        pose[:, 2] += box[4] + 0.040 - 0.021 - center[:, 2]
        pos = pose[:, :3] - s.origin[ids]
        feet = s.foot_pos[ids] + (pos - s.pos[ids])[:, None, :]
        lattice = Lattice()
        candidates = lattice(torch.zeros(1, 2), torch.zeros(1, 2))
        labels = PlacementLabels(s.boxes[ids].cpu(), "cpu", "swing")(
            ids, pos, torch.zeros(1), feet, candidates
        )
        selected, valid = lattice.reference_index(labels)
        assert valid[0, 2] and selected[0, 2] == 12
        assert labels[0, 2, 12].tolist() == pytest.approx(
            [0.0, 0.038415, 0.0], abs=0.0001
        )
        s._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.sim.forward()
        *_, info = env.step(torch.zeros(2, 12))
        (row,) = info["episodes"]
        (hit,) = row["nonfoot_triggers"]
        assert hit["robot_shape_path"].endswith("/RL_knee_1")
        assert "/Obstacle_0_4/" in hit["partner_path"]
        assert hit["force_n"] > 60 and hit["same_leg_foot_peak_n"] == 0
        assert row["failure_pose_trace"][-1]["tilt_deg"] < 1.0
