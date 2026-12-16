"""Isaac Lab's ray-cast camera on the single T1 head optical frame."""

import math

import isaaclab.sim as sim_utils
import numpy as np
import torch
import trimesh
from isaaclab.sensors import RayCasterCameraCfg
from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from pxr import UsdGeom

_MESH_PATH = "/World/ToFMesh"
_MOUNT_PATH = "/Robot/BASELINK/tof_main"


def validate_mount(env_path: str, camera_cfg: dict) -> None:
    """Reject stale TOML extrinsics before the first training rollout."""
    prim = sim_utils.get_current_stage().GetPrimAtPath(env_path + _MOUNT_PATH)
    if not prim.IsValid():
        raise ValueError(f"Missing T1 optical frame at {env_path + _MOUNT_PATH}")
    pose = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation()).T
    pitch = math.radians(camera_cfg["pitch_deg"])
    c, s = math.cos(pitch), math.sin(pitch)
    optical = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])
    if not (
        np.allclose(pose[:3, 3], camera_cfg["xyz"], atol=1e-6, rtol=0)
        and np.allclose(pose[:3, :3], optical, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "tof_main pose differs from the configuration. Check the mount and rebuild the USD with scripts/build_usd.py."
        )


def attach(camera_cfg: dict, depth_mode: str = "axial") -> RayCasterCameraCfg:
    """Configure the existing ROS optical Xform. Read lazily on the 10 Hz policy subcycle."""
    width, height = camera_cfg["width"], camera_cfg["height"]
    fov_x, fov_y = camera_cfg["fov_x"], camera_cfg["fov_y"]
    if not (width > 0 and height > 0 and 0 < fov_x < 180 and 0 < fov_y < 180):
        raise ValueError("Expected positive resolution and camera FOVs in (0, 180) degrees")
    tx, ty = math.tan(math.radians(fov_x / 2)), math.tan(math.radians(fov_y / 2))
    # Isaac Lab samples at pixel centers (i + 0.5, j + 0.5).
    cx, cy = width / 2, height / 2
    pattern = PinholeCameraPatternCfg.from_intrinsic_matrix(
        intrinsic_matrix=[cx / tx, 0.0, cx, 0.0, cy / ty, cy, 0.0, 0.0, 1.0],
        width=width,
        height=height,
    )
    max_distance = camera_cfg["max_depth"]
    if depth_mode == "axial":
        data_type = "distance_to_image_plane"
        # The ray tracer limits radial distance. Keep corner rays up to the far plane.
        max_distance *= math.sqrt(1 + tx**2 + ty**2)
    elif depth_mode == "radial":
        data_type = "distance_to_camera"
    else:
        raise ValueError(f"Unknown depth mode {depth_mode!r}")
    return RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}" + _MOUNT_PATH,
        spawn=None,
        offset=RayCasterCameraCfg.OffsetCfg(convention="ros"),
        mesh_prim_paths=[_MESH_PATH],
        update_period=0.0,
        max_distance=max_distance,
        pattern_cfg=pattern,
        data_types=[data_type],
    )


def mesh_scene(origins: torch.Tensor, offsets: torch.Tensor, boxes: torch.Tensor, count: int) -> None:
    """Mirror all static colliders into one ray target after cloning and before sim.reset()."""
    # A closed scene can remain referenced when the next scene is created
    # in the same process. Invalidate only our own (path, device) entry.
    BaseRayCaster.meshes.pop((_MESH_PATH, str(origins.device)), None)
    floor = trimesh.creation.box(extents=(23.0, 16.0 * count, 0.1))
    parts = [floor.apply_translation((0.0, 0.0, -0.05))]
    # Single-course tasks retain their original row in the padded course table.
    for offset, lane in zip(offsets.tolist(), boxes.tolist(), strict=True):
        for x, y, hx, hy, top in lane:
            if top > 0:
                box = trimesh.creation.box(extents=(2 * hx, 2 * hy, top))
                parts.append(box.apply_translation((x, y + offset[1], top / 2)))

    # Build the local geometry once. The ray caster uses a single world-space mesh.
    local = trimesh.util.concatenate(parts)
    vertices = np.asarray(local.vertices, dtype=np.float32)
    faces = np.asarray(local.faces, dtype=np.int32)
    points = vertices[None] + origins.detach().cpu().numpy()[:, None, :]
    starts = np.arange(len(origins), dtype=np.int32) * len(vertices)
    indices = faces[None] + starts[:, None, None]
    mesh = UsdGeom.Mesh.Define(sim_utils.get_current_stage(), _MESH_PATH)
    mesh.CreatePointsAttr(points.reshape(-1, 3))
    mesh.CreateFaceVertexCountsAttr(np.full(indices.size // 3, 3, dtype=np.int32))
    mesh.CreateFaceVertexIndicesAttr(indices.ravel())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
