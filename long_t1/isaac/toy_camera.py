"""World-space ToF ray-cast mesh spawner for the 12-level dense toy course (Isaac Lab 3.1 compatible)."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import numpy as np
import trimesh
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom

from .camera import _MESH_PATH
from .layout_bank import physical_courses
from .toy_world import MAX_TOY_BOXES, ToyFieldSpec


@configclass
class ToyRayMeshCfg(sim_utils.SpawnerCfg):
    scene_name: str = MISSING
    layout_seed: int = MISSING
    max_boxes: int = MAX_TOY_BOXES
    random_shapes: bool = False
    variant: int = -1


def spawn_toy_ray_mesh(
    prim_path: str,
    cfg: ToyRayMeshCfg,
    translation=None,
    orientation=None,
) -> Usd.Prim:
    """Merge floor + all active toy AABBs across cloned env origins into /World/ToFMesh."""
    spec = ToyFieldSpec()
    offsets, boxes, count = physical_courses(cfg.scene_name, cfg.layout_seed, random_shapes=cfg.random_shapes, variant=cfg.variant)

    sim = sim_utils.SimulationContext.instance()
    plan = sim.get_clone_plan()
    if plan is None:
        raise RuntimeError("The T1 ToF mesh requires an InteractiveScene clone plan.")
    raw_origins = plan.positions if hasattr(plan, "positions") else plan["origins"]
    origins = np.asarray(raw_origins, dtype=np.float32)

    BaseRayCaster.meshes.pop((prim_path, str(sim.device)), None)
    floor = trimesh.creation.box(extents=(23.0, spec.lane_spacing * count, 0.10))
    parts = [floor.apply_translation((0.0, 0.0, -0.05))]
    for lane_idx in range(count):
        y_off = float(offsets[lane_idx])
        for box in boxes[lane_idx]:
            cx, cy, hx, hy, top = (float(v) for v in box)
            if top <= 0.0:
                continue
            m = trimesh.creation.box(extents=(2.0 * hx, 2.0 * hy, top))
            parts.append(m.apply_translation((cx, cy + y_off, 0.5 * top)))

    local = trimesh.util.concatenate(parts)
    vertices = np.asarray(local.vertices, dtype=np.float32)
    faces = np.asarray(local.faces, dtype=np.int32)
    points = vertices[None] + origins[:, None, :]
    starts = np.arange(len(origins), dtype=np.int32) * len(vertices)
    indices = faces[None] + starts[:, None, None]
    mesh = UsdGeom.Mesh.Define(sim_utils.get_current_stage(), prim_path)
    mesh.CreatePointsAttr(points.reshape(-1, 3))
    mesh.CreateFaceVertexCountsAttr(np.full(indices.size // 3, 3, dtype=np.int32))
    mesh.CreateFaceVertexIndicesAttr(indices.ravel())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return mesh.GetPrim()


def toy_ray_mesh_cfg(scene_name: str, layout_seed: int, max_boxes: int = MAX_TOY_BOXES, *, random_shapes=False, variant=-1) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=_MESH_PATH,
        cloning_contexts=(),
        spawn=ToyRayMeshCfg(
            func=spawn_toy_ray_mesh,
            visible=False,
            scene_name=scene_name,
            layout_seed=layout_seed,
            max_boxes=max_boxes,
            random_shapes=random_shapes,
            variant=variant,
        ),
    )
