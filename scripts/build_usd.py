"""Build the standalone T1 articulation. Run in a separate offline Python venv.

    python -m pip install mujoco==4.1.0 usd-core==26.8
    python scripts/build_usd.py

Isaac Lab reads the committed USDA without importing this script or usd-core.
Spawn the robot with root z=0.40 m, the MJCF home joint positions, and the
configured actuator gains. All link transforms are relative to BASELINK at home.
"""

import argparse
import hashlib
import math
import tomllib
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "long_t1/assets/t1.xml"
OUTPUT = SOURCE.with_suffix(".usda")


def pose(prim, position, quaternion):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quaternion))


def add_geom(stage, path, m, i, material):
    """MuJoCo cylinders and capsules store half-lengths along local Z."""
    kind = mj.mjtGeom(m.geom_type[i])
    size = m.geom_size[i]
    where = path.AppendChild(m.geom(i).name)
    if kind == mj.mjtGeom.mjGEOM_BOX:
        shape = UsdGeom.Cube.Define(stage, where)
        shape.CreateSizeAttr(2.0)
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        shape = UsdGeom.Sphere.Define(stage, where)
        shape.CreateRadiusAttr(float(size[0]))
    elif kind in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE):
        cls = UsdGeom.Cylinder if kind == mj.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule
        shape = cls.Define(stage, where)
        shape.CreateRadiusAttr(float(size[0]))
        shape.CreateHeightAttr(float(2 * size[1]))
        shape.CreateAxisAttr("Z")
    else:
        raise ValueError(f"Unsupported geom {where}")
    prim = shape.GetPrim()
    pose(prim, m.geom_pos[i], m.geom_quat[i])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*map(float, m.geom_rgba[i, :3]))])
    if m.geom_contype[i] or m.geom_conaffinity[i]:
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def add_joint(stage, m, i, paths):
    """Joint frames refer to the MJCF zero configuration, even at home."""
    if m.body_jntnum[i] == 0:
        name = m.body(i).name.removesuffix("_Link") + "_Joint"
        joint = UsdPhysics.FixedJoint.Define(stage, "/T1/Joints/" + name)
    else:
        j = m.body_jntadr[i]
        if (m.body_jntnum[i] != 1 or m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE
                or np.any(m.jnt_pos[j]) or m.qpos0[m.jnt_qposadr[j]] != 0):
            raise ValueError(f"Expected one zero-centred hinge in {m.body(i).name}")
        axis = tuple(m.jnt_axis[j])
        token = {(1, 0, 0): "X", (0, 1, 0): "Y", (0, 0, 1): "Z"}[axis]
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/T1/Joints/" + m.joint(j).name)
        joint.CreateAxisAttr(token)
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            joint.CreateLowerLimitAttr(math.degrees(lo))
            joint.CreateUpperLimitAttr(math.degrees(hi))
        prim = joint.GetPrim()
        armature = m.dof_armature[m.jnt_dofadr[j]]
        if armature:
            # Both solvers store reflected inertia in kg m^2. Author their API
            # tokens directly so the builder needs only upstream OpenUSD.
            for api, attr in (("PhysxJointAPI", "physxJoint:armature"),
                              ("NewtonJointAPI", "newton:armature")):
                prim.AddAppliedSchema(api)
                prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float,
                                     custom=False).Set(float(armature))
        home = m.key("home").qpos[m.jnt_qposadr[j]]
        prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float,
                             custom=False).Set(math.degrees(home))
        # Leave control to Isaac Lab. Wheels have no position limits or motor.
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(math.degrees(home))
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
        if m.jnt_actfrclimited[j]:
            drive.CreateMaxForceAttr(float(m.jnt_actfrcrange[j, 1]))
    joint.CreateBody0Rel().SetTargets([paths[m.body_parentid[i]]])
    joint.CreateBody1Rel().SetTargets([paths[i]])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*m.body_pos[i]))
    joint.CreateLocalRot0Attr(Gf.Quatf(*m.body_quat[i]))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))


def build():
    m = mj.MjModel.from_xml_path(str(SOURCE))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    root = m.body("BASELINK").id
    if not np.allclose(d.xquat[root], (1, 0, 0, 0)):
        raise ValueError("Expected upright BASELINK at home")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    top = UsdGeom.Xform.Define(stage, "/T1").GetPrim()
    stage.SetDefaultPrim(top)
    stage.GetRootLayer().customLayerData = {
        "sourceSHA256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "generator": "scripts/build_usd.py",
    }
    material = UsdShade.Material.Define(stage, "/T1/Surface")
    surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mu = float(m.geom_friction[0, 0])
    if not np.allclose(m.geom_friction[:, 0], mu):
        raise ValueError("The T1 asset expects one sliding friction coefficient")
    surface.CreateStaticFrictionAttr(mu)
    surface.CreateDynamicFrictionAttr(mu)
    surface.CreateRestitutionAttr(0.0)
    UsdGeom.Scope.Define(stage, "/T1/Joints")
    # Sibling links prevent nested rigid bodies and keep all paths relocatable.
    paths = {i: top.GetPath().AppendChild(m.body(i).name) for i in range(1, m.nbody)}
    for i, path in paths.items():
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        pose(prim, d.xpos[i] - d.xpos[root], d.xquat[i])
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        inertia = UsdPhysics.MassAPI.Apply(prim)
        inertia.CreateMassAttr(float(m.body_mass[i]))
        inertia.CreateCenterOfMassAttr(Gf.Vec3f(*m.body_ipos[i]))
        inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*m.body_inertia[i]))
        inertia.CreatePrincipalAxesAttr(Gf.Quatf(*m.body_iquat[i]))
        if i == root:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        else:
            add_joint(stage, m, i, paths)
        for g in np.flatnonzero(m.geom_bodyid == i):
            add_geom(stage, path, m, g, material)
        for s in np.flatnonzero(m.site_bodyid == i):
            site = UsdGeom.Xform.Define(stage, path.AppendChild(m.site(s).name))
            pose(site.GetPrim(), m.site_pos[s], m.site_quat[s])
    for signature in m.exclude_signature:
        a, b = divmod(int(signature), 1 << 16)
        api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(paths[a]))
        api.CreateFilteredPairsRel().AddTarget(paths[b])

    # One optical frame for the analytic ToF raycaster. No render products.
    camera = tomllib.loads((ROOT / "configs/t1.toml").read_text())["camera"]
    angle = math.radians(camera["pitch_deg"])
    s, c = math.sin(angle), math.cos(angle)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.array([0, -s, c, -1, 0, 0, 0, -c, -s]))
    frame = UsdGeom.Xform.Define(stage, paths[root].AppendChild("tof_main")).GetPrim()
    pose(frame, camera["xyz"], quat)
    frame.SetDocumentation("Estimated optical frame, X right, Y down, Z forward.")
    return stage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.suffix != ".usda":
        parser.error("--output must end in .usda")
    stage = build()
    text = stage.GetRootLayer().ExportToString().rstrip() + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(f"Generated {args.output}")
