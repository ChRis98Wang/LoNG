"""Offline USD checks. Loading the stage here does not require Isaac Sim."""
import hashlib
import math
import runpy
import tomllib
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "long_t1/assets/t1.usda"
XML = ASSET.with_suffix(".xml")


def test_asset_is_standalone_and_matches_source():
    text = ASSET.read_text(encoding="utf-8")
    assert text.startswith("#usda 1.0")
    assert hashlib.sha256(XML.read_bytes()).hexdigest() in text
    assert "@" not in text
    assert text.count("def PhysicsRevoluteJoint ") == 14
    assert text.count("def PhysicsFixedJoint ") == 2
    assert text.count('"PhysicsCollisionAPI"') == 20


@pytest.fixture(scope="module")
def usd():
    pytest.importorskip("pxr", reason="Optional offline tests require usd-core")
    from pxr import Usd
    stage = Usd.Stage.Open(str(ASSET))
    assert stage.GetDefaultPrim().GetPath() == "/T1"
    return stage


def test_generator_roundtrip(usd):
    generator = runpy.run_path(str(ROOT / "scripts/build_usd.py"))
    built = generator["build"]()
    assert built.GetRootLayer().ExportToString() == usd.GetRootLayer().ExportToString()


def test_floating_articulation_survives_reference(usd):
    from pxr import Usd, UsdGeom, UsdPhysics

    assert UsdGeom.GetStageUpAxis(usd) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(usd) == UsdPhysics.GetStageKilogramsPerUnit(usd) == 1
    stage = Usd.Stage.CreateInMemory()
    root = "/World/envs/env_0/Robot"
    stage.DefinePrim(root, "Xform").GetReferences().AddReference(str(ASSET))
    parse = getattr(UsdPhysics, "UsdPhysicsLoadStageFromPrimRange", None)
    physics = (parse or UsdPhysics.LoadUsdPhysicsFromRange)(stage, [root])
    kind = UsdPhysics.ObjectType
    assert all(d.isValid for _, descs in physics.values() for d in descs)
    (art,) = physics[kind.Articulation][1]
    assert list(map(str, art.rootPrims)) == [root + "/BASELINK"]
    assert len(art.articulatedBodies) == 17
    assert len(art.articulatedJoints) == 16
    assert {p.name for p in physics[kind.FixedJoint][0]} == {"FL_FOOT_Joint", "FR_FOOT_Joint"}
    assert len(physics[kind.RevoluteJoint][0]) == 14
    assert sum(len(d.filteredCollisions) for d in physics[kind.RigidBody][1]) == 22
    shapes = [s for k in (kind.CubeShape, kind.CylinderShape, kind.SphereShape)
              for s in physics[k][1]]
    assert len(shapes) == 20
    for s in shapes:
        assert s.collisionEnabled and str(s.materials[0]) == root + "/Surface"


def test_links_colliders_and_joint_limits_match_mjcf(usd):
    from pxr import UsdGeom, UsdPhysics

    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    cache = UsdGeom.XformCache()
    for i in range(1, m.nbody):
        link = usd.GetPrimAtPath("/T1/" + m.body(i).name)
        mass = UsdPhysics.MassAPI(link)
        assert mass.GetMassAttr().Get() == pytest.approx(m.body_mass[i])
        np.testing.assert_allclose(mass.GetCenterOfMassAttr().Get(), m.body_ipos[i], atol=1e-8)
        np.testing.assert_allclose(mass.GetDiagonalInertiaAttr().Get(), m.body_inertia[i], atol=1e-8)
        axes = mass.GetPrincipalAxesAttr().Get()
        np.testing.assert_allclose([axes.GetReal(), *axes.GetImaginary()], m.body_iquat[i], atol=1e-7)
        pose = np.asarray(cache.GetLocalToWorldTransform(link)).T
        np.testing.assert_allclose(pose[:3, :3], d.xmat[i].reshape(3, 3), atol=1e-7)
        np.testing.assert_allclose(pose[:3, 3], d.xpos[i] - d.qpos[:3], atol=1e-7)
    for i in range(m.ngeom):
        body = m.body(m.geom_bodyid[i]).name
        geom = usd.GetPrimAtPath(f"/T1/{body}/{m.geom(i).name}")
        assert geom.HasAPI(UsdPhysics.CollisionAPI) == bool(m.geom_contype[i] or m.geom_conaffinity[i])
        pose = np.asarray(cache.GetLocalToWorldTransform(geom)).T
        np.testing.assert_allclose(pose[:3, 3], d.geom_xpos[i] - d.qpos[:3], atol=1e-7)
        rotation = pose[:3, :3]
        np.testing.assert_allclose(rotation / np.linalg.norm(rotation, axis=0),
                                   d.geom_xmat[i].reshape(3, 3), atol=1e-7)
        if geom.IsA(UsdGeom.Cube):
            np.testing.assert_allclose(np.linalg.norm(rotation, axis=0), m.geom_size[i], atol=1e-7)
        else:
            assert geom.GetAttribute("radius").Get() == pytest.approx(m.geom_size[i, 0])
            if not geom.IsA(UsdGeom.Sphere):
                assert geom.GetAttribute("height").Get() == pytest.approx(2 * m.geom_size[i, 1])
    for i in range(1, m.njnt):
        prim = usd.GetPrimAtPath("/T1/Joints/" + m.joint(i).name)
        joint = UsdPhysics.RevoluteJoint(prim)
        assert joint.GetAxisAttr().Get() == "XYZ"[np.argmax(m.jnt_axis[i])]
        child = m.jnt_bodyid[i]
        assert joint.GetBody0Rel().GetTargets()[0].name == m.body(m.body_parentid[child]).name
        assert joint.GetBody1Rel().GetTargets()[0].name == m.body(child).name
        np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), m.body_pos[child], atol=1e-7)
        q = prim.GetAttribute("state:angular:physics:position").Get()
        assert math.radians(q) == pytest.approx(d.qpos[m.jnt_qposadr[i]])
        drive = UsdPhysics.DriveAPI(prim, "angular")
        assert drive.GetStiffnessAttr().Get() == drive.GetDampingAttr().Get() == 0
        limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
        if m.jnt_limited[i]:
            np.testing.assert_allclose(np.radians(limits), m.jnt_range[i], atol=1e-6)
            assert drive.GetMaxForceAttr().Get() == 32
            for key in ("newton:armature", "physxJoint:armature"):
                assert prim.GetAttribute(key).Get() == pytest.approx(0.002)
        else:
            assert m.joint(i).name in ("RL_FOOT_Joint", "RR_FOOT_Joint")
            assert limits == [-math.inf, math.inf]


def test_only_main_optical_frame(usd):
    from pxr import UsdGeom

    camera = tomllib.loads((ROOT / "configs/t1.toml").read_text())["camera"]
    frames = [p for p in usd.Traverse() if p.GetName().startswith("tof_") or p.IsA(UsdGeom.Camera)]
    assert [str(p.GetPath()) for p in frames] == ["/T1/BASELINK/tof_main"]
    pose = np.asarray(UsdGeom.Xformable(frames[0]).GetLocalTransformation()).T
    pitch = math.radians(camera["pitch_deg"])
    s, c = math.sin(pitch), math.cos(pitch)
    np.testing.assert_allclose(pose[:3, 3], camera["xyz"])
    np.testing.assert_allclose(pose[:3, :3], [[0, -s, c], [-1, 0, 0], [0, -c, -s]], atol=1e-8)
