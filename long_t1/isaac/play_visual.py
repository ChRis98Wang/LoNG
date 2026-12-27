"""Prepare a private, mesh-visible T1 USD for one native Isaac Lab Play session."""

from pathlib import Path

import numpy as np


def build_visual_usd(source: Path, mesh_path: Path, destination: Path) -> Path:
    """Copy the stock self-contained T1 layer and add link-local visual meshes.

    The generated USD retains the stock articulation, collision primitives,
    masses, IMU and optical frame. No simulator is stepped to build it.
    """
    import mujoco as mj
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    from ..play_mesh import visual_model

    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if source == destination or (destination.exists() and source.samefile(destination)):
        raise ValueError("Play needs a separate USD destination")
    # OpenAsAnonymous also protects a training stage cached by this process.
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(source)))
    root = stage.GetDefaultPrim()
    if not root or not stage.GetPrimAtPath(
        root.GetPath().AppendPath("BASELINK/tof_main")
    ):
        raise ValueError(f"Missing T1 head ToF frame in {source}")

    model = visual_model(mesh_path)
    for i in range(1, model.nbody):
        name = model.body(i).name
        link = root.GetChild(name)
        if not link or not link.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Missing rigid link {name} in {source}")
        # Newton draws default/proxy purpose. Keep every original collider
        # active, including the wheel cylinders, but never draw it as a shell.
        for child in link.GetChildren():
            if child.IsA(UsdGeom.Gprim):
                geom = UsdGeom.Imageable(child)
                geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
                geom.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        for j in np.flatnonzero(model.geom_bodyid == i):
            if model.geom_type[j] != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Expected only T1 visual meshes on {name}")
            mesh = model.geom_dataid[j]
            va, fa = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[va : va + model.mesh_vertnum[mesh]]
            faces = model.mesh_face[fa : fa + model.mesh_facenum[mesh]]
            # MuJoCo recentres mesh vertices and folds the inverse transform
            # into geom_pos/quat, along with any URDF visual origin. Bake it
            # once in the body frame, without the articulation's home pose.
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, model.geom_quat[j])
            xyz = (vertices @ rotation.reshape(3, 3).T + model.geom_pos[j]).astype(
                np.float32
            )
            prim = UsdGeom.Mesh.Define(
                stage, link.GetPath().AppendChild(f"PlayMesh_{j}")
            )
            prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
            prim.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32))
            )
            prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            prim.CreateExtentAttr(
                Vt.Vec3fArray.FromNumpy(np.stack((xyz.min(0), xyz.max(0))))
            )
            prim.CreateDisplayColorAttr([Gf.Vec3f(*map(float, model.geom_rgba[j, :3]))])

    if not stage.GetRootLayer().Export(str(destination)):
        raise OSError(f"Could not write visual asset {destination}")
    return destination
