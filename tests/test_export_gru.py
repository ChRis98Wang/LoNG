"""Verify host gain semantics, recurrent feedback, and combined artifact constraints."""

from pathlib import Path

import numpy as np
import pytest
import torch

from long_t1.gru_odom import ResidualOdomGRU
from long_t1.isaac import toy_train
from long_t1.odom_runtime import SCHEMA
from long_t1.run import make_model
from scripts import export_actor, export_gru


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    pytest.importorskip("onnx")
    root = tmp_path_factory.mktemp("gru")
    ckpt, actor = root / "latest.pt", root / "actor.onnx"
    settings = Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
    cfg = toy_train.build_long_cfg_from_toy_yaml(toy_train.load_settings(settings))
    toy_train.configure_placement(cfg, "clearance")
    toy_train.configure_control(cfg, "spatial")
    cfg["actor_schema"] = "t1-odo-z-v1"
    cfg["camera"]["max_depth"] = 6.0
    cfg["train"]["hidden"] = 64
    cfg["gru_odom"] = {"gain": 0.25, "schema": SCHEMA}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2091)
        gru = ResidualOdomGRU()
        with torch.no_grad():
            gru.head[-1].weight.normal_(0.0, 0.1)
            gru.head[-1].bias.fill_(0.5)
        model = make_model(cfg, "cpu")
        torch.save(
            {
                "config": cfg,
                "model": model.state_dict(),
                "gru_odom": {"model": gru.state_dict()},
            },
            ckpt,
        )
        export_actor.export_actor(ckpt, actor)
    return ckpt, actor, gru


def test_export_gru_and_feedback(pair, tmp_path, monkeypatch):
    import onnx
    from onnx.reference import ReferenceEvaluator

    ckpt, actor, gru = pair
    out = tmp_path / "odom.onnx"
    stats = export_gru.export_gru(ckpt, out, actor)
    assert stats["ticks"] == 128 and stats["resets"] == 3
    assert max(stats["max_abs_error"].values()) < 1e-4
    assert stats["gain"] == 0.25 and stats["gain_applied_by"] == "host"
    assert (
        stats["combined_bytes"]
        == out.stat().st_size + actor.stat().st_size
        < 15_000_000
    )
    graph = onnx.load(out, load_external_data=False)
    assert all(not t.external_data for t in graph.graph.initializer)
    features, hidden = torch.zeros(1, 51), gru.initial_state(1)
    residual, _ = ReferenceEvaluator(graph).run(
        None, {"features": features.numpy(), "hidden": hidden.numpy()}
    )
    expected = gru.step(features, hidden)[0].detach().numpy()
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(residual, expected, atol=1e-6)
    with pytest.raises(FileExistsError):
        export_gru.export_gru(ckpt, out, actor)
    monkeypatch.setattr(export_gru, "LIMIT", stats["combined_bytes"])
    blocked = tmp_path / "too_large.onnx"
    with pytest.raises(ValueError, match="combined"):
        export_gru.export_gru(ckpt, blocked, actor)
    assert not blocked.exists()


def test_export_rejects_external_actor_and_invalid_gru(pair, tmp_path):
    import onnx

    ckpt, actor, _ = pair
    external, out = tmp_path / "external.onnx", tmp_path / "odom.onnx"
    onnx.save(
        onnx.load(actor),
        external,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    (tmp_path / "weights.bin").unlink()
    with pytest.raises(ValueError, match="External weights"):
        export_gru.export_gru(ckpt, out, external)
    invalid = tmp_path / "invalid.pt"
    data = torch.load(ckpt, map_location="cpu", weights_only=True)
    data["gru_odom"]["model"]["head.2.bias"][0] = float("nan")
    torch.save(data, invalid)
    with pytest.raises(ValueError, match="Non-finite"):
        export_gru.export_gru(invalid, out, actor)
    del data["gru_odom"]
    torch.save(data, invalid)
    with pytest.raises(ValueError, match="GRU odometry checkpoint"):
        export_gru.export_gru(invalid, out, actor)
    assert not out.exists()
