"""CPU checks for rest, vertical axes and single-file actor export."""

import math
from pathlib import Path

import pytest
import torch

from long_t1.angles import safe_atan2
from long_t1.isaac import toy_train
from long_t1.run import make_model
from scripts import export_actor

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"


def test_safe_atan2_origin_signed_zeros_axes_and_quadrants():
    x = torch.tensor([0.0, -0.0, -0.0, 0.0, -1.0, -1.0, 1.0, 1.0], requires_grad=True)
    y = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 0.5, -0.5], requires_grad=True)
    angles = safe_atan2(y, x)
    torch.testing.assert_close(
        angles[:4], x.new_tensor([0, 0, math.pi / 2, -math.pi / 2])
    )
    torch.testing.assert_close(angles[4:], torch.atan2(y[4:], x[4:]))
    angles.sum().backward()
    assert x.grad.isfinite().all() and y.grad.isfinite().all()


def test_onnx_angle_axes_have_no_intermediate_zero_division(tmp_path):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx.reference import ReferenceEvaluator

    class Angles(torch.nn.Module):
        def forward(self, y, x):
            return safe_atan2(y, x)

    x = torch.tensor([0.0, -0.0, 0.0, -0.0, -1.0, 1.0, -1.0, 1.0])
    y = torch.tensor([0.0, 0.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    path = tmp_path / "angles.onnx"
    torch.onnx.export(
        Angles(), (y, x), path, input_names=["y", "x"], dynamo=False, opset_version=18
    )
    session = ReferenceEvaluator(onnx.load(path))
    with np.errstate(divide="raise", invalid="raise"):
        result = session.run(None, {"y": y.numpy(), "x": x.numpy()})[0]
    torch.testing.assert_close(torch.from_numpy(result), safe_atan2(y, x))


def checkpoint(path, method, mode="free"):
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(CONFIG))
    if method in ("off", "on"):
        cfg["ppo"]["risk_field"] = 0.0 if method == "off" else 0.25
    else:
        toy_train.configure_placement(cfg, method)
    if mode != "free":
        toy_train.configure_control(cfg, mode)
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["camera"]["max_depth"] = 6.0
    cfg["train"]["hidden"] = 64
    torch.manual_seed(2026)
    model = make_model(cfg, "cpu")
    with torch.no_grad():
        if method == "on":
            model.risk_field.residual.weight.copy_(torch.eye(12))
        if method in ("probability", "clearance"):
            # Activate a noncentral proposal instead of testing a dormant branch.
            bias = model.placement.predict.bias.view(4, 25)
            high = 2.0 if method == "probability" else -2.0
            bias.fill_(high)
            bias[:, 18] = -high
    torch.save({"config": cfg, "model": model.state_dict()}, path)


@pytest.mark.parametrize(
    ("method", "mode"),
    [
        ("off", "free"),
        ("on", "free"),
        ("probability", "free"),
        ("clearance", "free"),
        ("probability", "locked"),
        ("clearance", "spatial"),
    ],
)
def test_export_rest_stops_and_independent_feedback(method, mode, tmp_path):
    pytest.importorskip("onnx")
    src, dst = tmp_path / "latest.pt", tmp_path / "model.onnx"
    checkpoint(src, method, mode)
    stats = export_actor.export_actor(src, dst)
    assert 0 < stats["bytes"] == dst.stat().st_size < 15_000_000
    assert stats["ticks"] == 128 and stats["zero_phase_ticks"] == 39
    assert max(stats["max_abs_error"].values()) <= 1e-4
    assert stats["sru_shape"] == [2 if mode == "free" else 3, 1, 64]
    assert ("odom_pose" in stats["inputs"]) == (mode != "free")
    assert ("foothold_map" in stats["inputs"]) == (mode == "spatial")
    if mode != "free":
        assert stats["noncentral_lock_ticks"] > 0
    with pytest.raises(FileExistsError):
        export_actor.export_actor(src, dst)


def test_refuse_incompatible_and_oversize_exports(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    src, dst = tmp_path / "latest.pt", tmp_path / "model.onnx"
    torch.save({"config": {"pff": {}}}, src)
    with pytest.raises(ValueError, match="PFF"):
        export_actor.export_actor(src, dst)
    torch.save({"config": {"actor_schema": "legacy"}}, src)
    with pytest.raises(ValueError, match="sensor-only"):
        export_actor.export_actor(src, dst)
    checkpoint(src, "on")
    monkeypatch.setattr(export_actor, "LIMIT", 1)
    with pytest.raises(ValueError, match="15 MB"):
        export_actor.export_actor(src, dst)
    assert not dst.exists()
