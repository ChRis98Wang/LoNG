"""Sparse Newton diagnostic only. Both tests run on CPU without a desktop."""

from pathlib import Path

import numpy as np
import pytest
import torch


def test_pair_history_excludes_floor_and_preserves_ambiguity():
    wp = pytest.importorskip("warp")
    from long_t1.isaac.contact_pairs import _advance, _partners

    device = "cpu"
    history = wp.full((3, 3), -1, dtype=wp.int32, device=device)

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
    wp.launch(_advance, dim=3, inputs=[history], device=device)
    assert history.numpy().tolist() == [[-1] * 3, [-2, -1, 4], [-1] * 3]


def test_newton_l0_pair_ids_follow_normal_history(monkeypatch):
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
        residual = d.net_normal_forces_w_history.torch - d.normal_force_matrix_w_history.torch.sum(3)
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
        center = link[:, :3] + rotate(link[:, 3:], torch.tensor([[0.0, -0.015, -0.245]]))
        center -= s.origin[ids]
        i = int(s.boxes[0, :, 4].argmax())
        box = s.boxes[0, i]
        pose[:, :2] += box[:2] - center[:, :2]
        pose[:, 1] += box[3] - 0.002
        pose[:, 2] += box[4] + 0.040 - 0.020 - center[:, 2]
        s._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.sim.forward()
        _, _, terminated, _, info = env.step(torch.zeros(2, 12))
        assert terminated.tolist() == [True, False]
        row, = info["episodes"]
        assert row["failure_causes"] == ["nonfoot_contact"]
        event = row["nonfoot_triggers"][0]
        assert event["link"] == "RL_KNEE_Link" and event["object"] == "toy"
        assert f"/Obstacle_0_{i}/" in event["partner_path"]
        assert event["force_n"] > event["threshold_n"]
        assert event["time_s"] <= event["peak_time_s"]
        assert event["partner_path"] == row["first_toy_contact"]["partner_path"]
        trace.close()
