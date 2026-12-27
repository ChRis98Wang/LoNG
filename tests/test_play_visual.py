"""OpenUSD smoke tests for native Isaac Lab Play, with no viewer or download."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from long_t1.isaac.play_visual import build_visual_usd
from long_t1.isaac.world import ASSET


def test_visual_usd_has_only_visible_link_meshes(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    src, dest = tmp_path / "t1.usda", tmp_path / "play.usdc"
    urdf = tmp_path / "model.urdf"
    (tmp_path / "part.obj").write_text(
        "v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\nv 0 0 0.01\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )
    original = Usd.Stage.CreateNew(str(src))
    original.SetDefaultPrim(UsdGeom.Xform.Define(original, "/T1").GetPrim())
    robot = ET.Element("robot", name="T1")
    names = [
        body.attrib["name"] for body in ET.parse(ASSET.with_suffix(".xml")).iter("body")
    ]
    for name in names:
        body = UsdGeom.Xform.Define(original, f"/T1/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(1.0)
        proxy = UsdGeom.Cube.Define(original, f"/T1/{name}/contact")
        UsdPhysics.CollisionAPI.Apply(proxy.GetPrim()).CreateCollisionEnabledAttr(True)
        visual = ET.SubElement(ET.SubElement(robot, "link", name=name), "visual")
        ET.SubElement(visual, "origin", xyz=".1 .2 .3", rpy=f"0 0 {np.pi / 2}")
        ET.SubElement(
            ET.SubElement(visual, "geometry"),
            "mesh",
            filename="part.obj",
            scale="1 2 3",
        )
    camera = "/T1/BASELINK/tof_main"
    pos = Gf.Vec3d(0.286, 0, -0.014)
    UsdGeom.Xform.Define(original, camera).AddTranslateOp().Set(pos)
    original.GetRootLayer().Save()
    before = src.read_bytes()
    ET.ElementTree(robot).write(urdf)

    assert build_visual_usd(src, urdf, dest) == dest
    assert src.read_bytes() == before
    assert proxy.ComputeVisibility() == "inherited"  # the cached stage is unchanged too
    stage = Usd.Stage.Open(str(dest))
    assert stage.GetDefaultPrim().GetName() == "T1"
    assert stage.GetPrimAtPath(camera).GetAttribute("xformOp:translate").Get() == pos
    assert len(names) == 17
    for name in names:
        link = stage.GetPrimAtPath(f"/T1/{name}")
        assert link.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.MassAPI(link).GetMassAttr().Get() == 1.0
        collision = link.GetChild("contact")
        assert UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get()
        assert UsdGeom.Imageable(collision).ComputeVisibility() == "invisible"
        assert UsdGeom.Imageable(collision).ComputePurpose() == "guide"
        (mesh,) = [UsdGeom.Mesh(c) for c in link.GetChildren() if c.IsA(UsdGeom.Mesh)]
        assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        assert mesh.ComputeVisibility() == "inherited"
        assert mesh.ComputePurpose() == "default"
        assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * 4
        xyz = np.asarray(mesh.GetPointsAttr().Get())
        np.testing.assert_allclose(xyz.min(0), [0.08, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(xyz.max(0), [0.1, 0.21, 0.33], atol=1e-6)

    with pytest.raises(ValueError, match="separate"):
        build_visual_usd(src, urdf, src)
