"""Check the first episode rather than subsequent resets."""

from pathlib import Path
import torch

from long_t1.isaac.evaluate import evaluation_ticks
from long_t1.isaac.frames import HeadToF
from long_t1.isaac.toy_train import build_long_cfg_from_toy_yaml, load_settings


def test_visual_ramp_before_first_reset():
    cfg = build_long_cfg_from_toy_yaml(
        load_settings(Path(__file__).resolve().parents[1] / "configs/toy_isaac.yaml")
    )
    cfg["camera_ticks"] = 9494
    camera = HeadToF(cfg, 16, "cpu", True)
    assert evaluation_ticks(cfg, 3, "checkpoint") == 9494
    assert evaluation_ticks(cfg, 3, "clean") == 0
    camera.total_steps = evaluation_ticks(cfg, 3, "full")
    camera.restart()
    camera.reset(torch.arange(16), heavy=1.0)
    assert (camera.params[:, 6:10].abs().sum(0) > 0).all()
