"""T1 joint specification and local course geometry shared by the task and tests."""

from pathlib import Path
from xml.etree import ElementTree as ET

import torch

from ..terrain import SCENES, layout

ASSET = Path(__file__).resolve().parents[1] / "assets" / "t1.usda"
LEGS = ("FL", "FR", "RL", "RR")
FEET = [leg + "_FOOT_Link" for leg in LEGS]
WHEELS = [leg + "_FOOT_Joint" for leg in LEGS[2:]]


def specification():
    xml = ET.parse(ASSET.with_suffix(".xml"))
    servos = xml.findall("actuator/position")
    names = [s.get("joint") for s in servos]
    limits = [list(map(float, s.get("ctrlrange").split())) for s in servos]
    home = list(map(float, xml.find("keyframe/key").get("ctrl").split()))
    if len(home) != 12 or names != [
        f"{leg}_{axis}_Joint" for leg in LEGS for axis in ("HIP_ROLL", "HIP_PITCH", "KNEE")
    ]:
        raise ValueError("T1 joint specification changed")
    return names, home, limits


def courses(scene, seed):
    """Each level has its own lane. Resets can move between lanes without rebuilding."""
    if scene not in (*SCENES, "curriculum"):
        raise ValueError(f"unknown scene {scene}")
    names = SCENES if scene == "curriculum" else (scene,)
    offsets = torch.zeros(len(SCENES), 3)
    boxes = torch.zeros(len(SCENES), 5, 5)
    for i, name in enumerate(names):
        j = SCENES.index(name)
        offsets[j, 1] = (i - (len(names) - 1) / 2) * 16.0
        row = torch.as_tensor(layout(name, seed + j), dtype=torch.float32)
        boxes[j, : len(row)] = row
    return offsets, boxes, len(names)
