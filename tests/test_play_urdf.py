"""Only mesh visuals may change when a local T1 URDF is attached."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from long_t1.play_urdf import attach_urdf


def _files(tmp_path):
    xml = ET.parse(Path(__file__).parents[1] / "long_t1/assets/t1.xml").getroot()
    folder = tmp_path / "meshes"
    folder.mkdir()
    (folder / "part.OBJ").write_text(
        "v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\nv 0 0 0.01\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )
    path = tmp_path / "urdf" / "t1.urdf"
    path.parent.mkdir()
    robot = ET.Element("robot", name="t1")
    paint = ET.SubElement(robot, "material", name="paint")
    ET.SubElement(paint, "color", rgba=".2 .4 .6 1")
    for body in xml.iter("body"):
        link = ET.SubElement(robot, "link", name=body.get("name").lower())
        visual = ET.SubElement(link, "visual")
        geo = ET.SubElement(visual, "geometry")
        ET.SubElement(geo, "mesh", filename="package://T1/meshes/part.obj")
        ET.SubElement(visual, "material", name="paint")
    base = robot.find("link")
    extra = ET.SubElement(base, "visual")
    geo = ET.SubElement(extra, "geometry")
    ET.SubElement(geo, "mesh", filename="../meshes/part.OBJ", scale="1 2 3")
    ET.SubElement(extra, "origin", xyz=".1 .2 .3", rpy=f"{np.pi / 2} {np.pi / 2} 0")
    ET.SubElement(ET.SubElement(extra, "material"), "color", rgba=".5 .5 .5 1")
    return xml, path, robot


def test_local_visual_meshes_are_nonphysical_and_follow_link_frames(tmp_path):
    xml, path, robot = _files(tmp_path)
    ET.ElementTree(robot).write(path)
    plain = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    assert attach_urdf(xml, path) == 18
    geoms = xml.findall(".//geom[@group='2']")
    assert len({g.get("name") for g in geoms}) == 18
    base_ex = xml.findall("./worldbody/body/geom[@group='2']")[1]
    np.testing.assert_allclose(
        np.fromstring(base_ex.get("quat"), sep=" "), [0.5, 0.5, 0.5, -0.5]
    )
    assert base_ex.get("pos") == "0.1 0.2 0.3"
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    assert model.nmesh == 2
    np.testing.assert_array_equal(model.mesh_scale, [[1, 1, 1], [1, 2, 3]])
    visual = model.geom_group == 2
    assert (model.geom_type[visual] == mj.mjtGeom.mjGEOM_MESH).all()
    assert not model.geom_contype[visual].any()
    assert not model.geom_conaffinity[visual].any()
    np.testing.assert_allclose(
        model.geom_rgba[visual][:2], [[0.2, 0.4, 0.6, 1], [0.5, 0.5, 0.5, 1]]
    )
    np.testing.assert_array_equal(plain.body_mass, model.body_mass)
    np.testing.assert_array_equal(plain.body_inertia, model.body_inertia)
    np.testing.assert_array_equal(plain.geom_type, model.geom_type[~visual])


@pytest.mark.parametrize(
    "bad", ["missing_link", "missing_file", "nonlocal", "bad_scale"]
)
def test_incompatible_urdf_cannot_leave_partial_visuals(tmp_path, bad):
    xml, path, robot = _files(tmp_path)
    link = robot.findall("link")[-1]
    mesh = link.find("visual/geometry/mesh")
    if bad == "missing_link":
        robot.remove(link)
    elif bad == "missing_file":
        mesh.set("filename", "../meshes/not_found.stl")
    elif bad == "nonlocal":
        mesh.set("filename", "https://example.org/part.obj")
    else:
        mesh.set("scale", "1 0 1")
    ET.ElementTree(robot).write(path)
    before = ET.tostring(xml)
    with pytest.raises(
        (FileNotFoundError, ValueError), match="RR_FOOT_Link|not_found|local T1|scale"
    ):
        attach_urdf(xml, path)
    assert ET.tostring(xml) == before


def test_direct_mesh_directory_has_full_link_coverage_and_opaque_wheels(tmp_path):
    import struct

    xml, _, _ = _files(tmp_path)
    folder = tmp_path / "meshes"
    # A binary STL tetrahedron exercises MuJoCo's actual mesh loader.
    a, b, c, d = [(0, 0, 0), (0.02, 0, 0), (0, 0.02, 0), (0, 0, 0.02)]
    faces = [(a, c, b), (a, b, d), (a, d, c), (b, c, d)]
    stl = (
        bytes(80)
        + struct.pack("<I", 4)
        + b"".join(struct.pack("<12fH", 0, 0, 0, *x, *y, *z, 0) for x, y, z in faces)
    )
    for body in xml.iter("body"):
        name = body.get("name")
        if name != "BASELINK":
            (folder / f"{name}.STL").write_bytes(stl)
    with pytest.raises(ValueError, match="BASELINK"):
        attach_urdf(xml, folder)
    (folder / "baselink.STL").write_bytes(stl)
    assert attach_urdf(xml, folder) == 17
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    visual = model.geom_group == 2
    assert model.nmesh == 17
    np.testing.assert_array_equal(model.geom_bodyid[visual], np.arange(1, 18))
    np.testing.assert_allclose(
        model.geom_rgba[visual][0], [0.50196, 0.63137, 0.70588, 1]
    )
    np.testing.assert_allclose(model.geom_rgba[visual][-1], [0.17, 0.19, 0.22, 1])


def test_visual_model_contains_no_robot_primitives(tmp_path):
    from long_t1.play_mesh import visual_model

    _, path, robot = _files(tmp_path)
    ET.ElementTree(robot).write(path)
    m = visual_model(path)
    assert m.nmocap == 17 and m.njnt == 0
    assert m.ngeom == 19  # base with two visual meshes, 16 other links and floor
    assert (m.geom_type[m.geom_bodyid > 0] == mj.mjtGeom.mjGEOM_MESH).all()
    assert not m.geom_contype.any() and not m.geom_conaffinity.any()
    assert m.vis.global_.offwidth == 1248 and m.vis.global_.offheight == 552
