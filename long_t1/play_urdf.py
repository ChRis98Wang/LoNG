"""Offline visual-only import for a local T1-V2 URDF and its STL/OBJ files."""

from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


def _mesh_file(urdf, filename):
    uri = urlsplit(filename.replace("\\", "/"))
    path = Path(unquote(uri.path))
    parent = urdf.parent
    if uri.scheme == "package" and uri.netloc:
        # ROS packages may be checked out under a different folder name.
        local = Path(unquote(uri.path).lstrip("/"))
        root = next(
            (p for p in urdf.parents if (p / "package.xml").is_file()),
            parent.parent if parent.name.lower() == "urdf" else parent,
        )
        candidates = [root / local, root.parent / uri.netloc / local, parent / local]
    elif (
        uri.scheme == "file" and uri.netloc in ("", "localhost") and path.is_absolute()
    ):
        candidates = [path]
    elif not uri.scheme and not uri.netloc:
        candidates = [parent / path, parent.parent / path]
    else:
        raise ValueError(f"Expected a local T1 mesh, got {filename!r}")
    if path.suffix.lower() not in (".stl", ".obj"):
        raise ValueError(f"Expected an STL or OBJ visual mesh, got {filename!r}")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
        if candidate.parent.is_dir():
            # Some exports differ in case, especially .STL vs .stl on Linux.
            matches = [
                p
                for p in candidate.parent.iterdir()
                if p.name.casefold() == candidate.name.casefold() and p.is_file()
            ]
            if len(matches) == 1:
                return matches[0].resolve()
    raise FileNotFoundError(f"Missing T1 visual mesh {filename!r} for {urdf}")


def _vector(value, size=3):
    vector = np.asarray(value.split(), dtype=np.float64)
    if vector.size != size or not np.isfinite(vector).all():
        raise ValueError(f"Expected {size} finite values, got {value!r}")
    return vector


def _text(vector):
    return " ".join(map(str, vector))


def _stock_links(folder, base):
    """T1-V2 STL exports already use each link's origin and metre units."""
    colors = {
        "BASELINK": "0.50196 0.63137 0.70588 1",
        "HIP_ROLL_LINK": "0.95 0.97 0.98 1",
        "HIP_PITCH_LINK": "0.87 0.91 0.93 1",
        "KNEE_LINK": "0.30 0.32 0.35 1",
        "FOOT_LINK": "0.17 0.19 0.22 1",
    }
    files = {p.name.casefold(): p for p in folder.iterdir() if p.is_file()}
    robot = ET.Element("robot")
    for body in base.iter("body"):
        name = body.attrib["name"]
        key = name.casefold()
        file = files.get(key + ".stl") or files.get(key + ".obj")
        if file is None:
            continue
        link = ET.SubElement(robot, "link", name=name)
        visual = ET.SubElement(link, "visual")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "mesh", filename=file.as_uri())
        part = name.split("_", 1)[-1].upper()
        ET.SubElement(ET.SubElement(visual, "material"), "color", rgba=colors[part])
    return robot


def attach_urdf(xml, path):
    """Attach every T1 link's visual meshes. Return the visual geom count.

    Pass a URDF using T1-V2 frames or its meshes/ directory. Only visual
    origins, meshes, scales and colors are imported. The simulation owns kinematics,
    inertials and contacts. Validate the entire set before changing the MJCF.
    """
    path = Path(path).expanduser().resolve(strict=True)
    base = xml.find("./worldbody/body[@name='BASELINK']")
    if base is None:
        raise ValueError("Expected a T1 MJCF with BASELINK")
    robot = _stock_links(path, base) if path.is_dir() else ET.parse(path).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Expected a URDF robot in {path}")
    links = {}
    for link in robot.findall("link"):
        name = link.get("name", "").casefold()
        if name in links:
            raise ValueError(f"Duplicate URDF link {name!r}")
        links[name] = link
    colors = {
        material.get("name"): material.find("color").get("rgba")
        for material in robot.findall("material")
        if material.get("name") and material.find("color") is not None
    }
    missing = []
    meshes = {}
    geoms = []
    for body in base.iter("body"):
        name = body.attrib["name"]
        link = links.get(name.casefold())
        before = len(geoms)
        for visual in link.findall("visual") if link is not None else ():
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            file = _mesh_file(path, mesh.get("filename", ""))
            scale = _vector(mesh.get("scale", "1 1 1"))
            if (scale == 0).any():
                raise ValueError(f"Zero mesh scale on {name}")
            key = (file, _text(scale))
            asset = meshes.setdefault(key, f"t1_urdf_asset_{len(meshes)}")
            origin = visual.find("origin")
            attrs = {} if origin is None else origin.attrib
            xyz = _vector(attrs.get("xyz", "0 0 0"))
            # URDF fixed XYZ angles, independent of the MJCF euler sequence.
            quat = np.empty(4)
            mj.mju_euler2Quat(quat, _vector(attrs.get("rpy", "0 0 0")), "XYZ")
            material = visual.find("material")
            color = visual.find("material/color")
            rgba = colors.get(material.get("name")) if material is not None else None
            if color is not None:
                rgba = color.get("rgba")
            geoms.append(
                (
                    body,
                    ET.Element(
                        "geom",
                        name=f"t1_urdf_{name}_{len(geoms)}",
                        type="mesh",
                        mesh=asset,
                        pos=_text(xyz),
                        quat=_text(quat),
                        rgba=_text(_vector(rgba or "0.66 0.73 0.78 1", 4)),
                        mass="0",
                        contype="0",
                        conaffinity="0",
                        group="2",
                    ),
                )
            )
        if len(geoms) == before:
            missing.append(name)
    if missing:
        raise ValueError(f"{path} lacks T1-V2 visual meshes for {', '.join(missing)}")
    assets = xml.find("asset")
    if assets is None:
        assets = ET.SubElement(xml, "asset")
    for (file, scale), name in meshes.items():
        ET.SubElement(
            assets, "mesh", name=name, file=str(file), scale=scale, inertia="convex"
        )
    for body, geom in geoms:
        body.append(geom)
    return len(geoms)
