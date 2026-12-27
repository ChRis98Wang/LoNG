"""One visual rig, driven by link poses from either simulator. No physics changes."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

from .isaac.world import ASSET
from .play_urdf import attach_urdf

# Original QD1_T1-V2 assets matching upstream xml/T1-V2.xml. Keep the binaries
# outside the training checkout. Verify the Git blob ID before atomic publication.
REV = "3a3a8b1bb31233f9add4362ccb9389821e85d86c"
SOURCE = f"https://raw.githubusercontent.com/QyroTech/qyro-t1-urdf/{REV}/meshes"
STL = {
    "FL_FOOT_Link.STL": "2a99bc8857bfecdfb1c68d08d569f3b6ad9b4a8b",
    "FL_HIP_PITCH_Link.STL": "a41c674ca7b1e6be77143dd6888861216e6b2bd6",
    "FL_HIP_ROLL_Link.STL": "8b52c81bb6137b232d35a20694c4b9e95b493eb4",
    "FL_KNEE_Link.STL": "04f016543404408293c1f49485c2b6ddd161d13a",
    "FR_FOOT_Link.STL": "1b65e7f140cbd5df8b21400218d4fceaf5a22800",
    "FR_HIP_PITCH_Link.STL": "0fffee267397f6c30dd461215ee1177dbaa6578e",
    "FR_HIP_ROLL_Link.STL": "9e4032f54ca0fb300376a9f87228d696ba65c306",
    "FR_KNEE_Link.STL": "29d8d0b6f3f483a14c29e1ef6c1a184243ec0973",
    "RL_FOOT_Link.STL": "d75ffda1b490bdcef333421a0d1e3420dee30486",
    "RL_HIP_PITCH_Link.STL": "d40d0614acdb988312c21f99b9ab8d21782d2c95",
    "RL_HIP_ROLL_Link.STL": "a6333744fb9af49a61e6eb78f219151f24633771",
    "RL_KNEE_Link.STL": "fc16aae184092066eb7930096ede4f2bf2b8e676",
    "RR_FOOT_Link.STL": "fc32a517b051c4b04632ecd5397290ac3309d9bc",
    "RR_HIP_PITCH_Link.STL": "621ebc3c3e3cda3ee246cbf773ac425ff2bf509a",
    "RR_HIP_ROLL_Link.STL": "31072ae23a3a81bfdf71e1cc02de1c1ab5c028fe",
    "RR_KNEE_Link.STL": "f3d7e9324120bc57f3d10845c7bd69c11bd10c36",
    "baselink.STL": "729604d2dbba06b027cb2faab715970f6206906a",
}


def _blob(data):
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def _fetch(folder, name):
    target = folder / name
    if target.is_file() and _blob(target.read_bytes()) == STL[name]:
        return
    with urlopen(f"{SOURCE}/{name}", timeout=40) as response:
        data = response.read(16 * 1024 * 1024)
    if _blob(data) != STL[name]:
        raise ValueError(f"Unexpected contents for {name}")
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def mesh_source(explicit=None):
    if explicit or os.environ.get("T1_MESHDIR"):
        return (
            Path(explicit or os.environ["T1_MESHDIR"]).expanduser().resolve(strict=True)
        )
    # Usual T1 project checkout, including toy/runs/<play checkout>.
    for root in dict.fromkeys([Path.cwd(), *list(ASSET.parents)[2:6]]):
        for folder in (
            root / "robot_source" / "meshes",
            root / "toy" / "robot_source" / "meshes",
            root / "qyro-t1-urdf" / "meshes",
        ):
            if all((folder / k).is_file() for k in STL):
                return folder
    cache = (
        Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "long-t1"
        / REV
        / "meshes"
    )
    cache.mkdir(parents=True, exist_ok=True)
    if not all((cache / k).is_file() for k in STL):
        print(
            f"Fetching original T1-V2 visual meshes from {SOURCE} into {cache}",
            flush=True,
        )
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda name: _fetch(cache, name), STL))
    except (ValueError, OSError) as e:
        raise RuntimeError(
            f"Cannot fetch verified T1-V2 visuals ({e}). Use --mesh-dir /path/to/meshes "
            f"or T1_MESHDIR. Source: https://github.com/QyroTech/qyro-t1-urdf/tree/{REV}/meshes"
        ) from e
    return cache


def visual_model(path):
    """Use flat mocap links so no joints, collision geoms or dynamics are copied."""
    source = ET.parse(ASSET.with_suffix(".xml")).getroot()
    attach_urdf(source, path)
    xml = ET.fromstring("""<mujoco>
      <visual>
        <global offwidth="1248" offheight="552" fovy="39"/>
        <quality offsamples="2" shadowsize="2048"/>
        <headlight ambient=".44 .46 .50" diffuse=".35 .36 .39" specular=".15 .15 .15"/>
        <rgba haze=".11 .17 .22 1"/>
      </visual>
      <statistic extent="2" center="0 0 0.3"/>
      <worldbody>
        <light pos="0 -1 4" dir=".23 .32 -1" diffuse=".56 .53 .50" specular=".25 .24 .22" type="directional"/>
        <geom type="plane" size="0 0 .05" material="floor" contype="0" conaffinity="0"/>
      </worldbody>
    </mujoco>""")
    assets = source.find("asset")
    xml.append(assets)
    ET.SubElement(
        assets,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        width="512",
        height="512",
        rgb1=".155 .217 .273",
        rgb2=".18 .25 .31",
        mark="edge",
        markrgb=".32 .43 .54",
    )
    ET.SubElement(
        assets,
        "material",
        name="floor",
        texture="tiles",
        texrepeat="2 2",
        texuniform="true",
        specular=".12",
        shininess=".1",
    )
    for link in source.iter("body"):
        dst = ET.SubElement(
            xml.find("worldbody"), "body", name=link.get("name"), mocap="true"
        )
        dst.extend(link.findall('geom[@type="mesh"]'))
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def _overlay(scene, kind, size, position, color):
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("Visual scene capacity exceeded")
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        g,
        kind,
        np.asarray(size, dtype=float),
        np.asarray(position, dtype=float),
        np.eye(3).ravel(),
        np.asarray(color, dtype=np.float32),
    )
    scene.ngeom += 1


class MeshView:
    """Keep a single offscreen context across all resets. Pose rows are xyz, xyzw."""

    def __init__(self, source=None):
        self.source = source
        self.renderer = None
        self.drag = self.pixel = None
        self.camera = mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.reset_camera()

    def reset_camera(self):
        self.camera.distance = 1.58
        self.camera.azimuth = 62
        self.camera.elevation = -26

    def mouse(self, cv, event, x, y, flags, _):
        self.pixel = (
            ((x - 1304) // 2, (y - 122) // 2)
            if 1304 <= x < 1880 and 122 <= y < 502
            else None
        )
        if event == cv.EVENT_LBUTTONUP:
            self.drag = None
        if not (16 <= x < 1264 and 64 <= y < 616):
            self.drag = None
            return
        cam = self.camera
        if event == cv.EVENT_LBUTTONDOWN:
            self.drag = (x, y)
        elif event == cv.EVENT_MOUSEMOVE and self.drag:
            cam.azimuth -= 0.32 * (x - self.drag[0])
            cam.elevation = np.clip(cam.elevation - 0.25 * (y - self.drag[1]), -89, -4)
            self.drag = (x, y)
        elif event == cv.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            cam.distance = np.clip(
                cam.distance * (1.12 if delta >= 32768 else 1 / 1.12), 0.65, 5.0
            )

    def _open(self):
        path = mesh_source(self.source)
        self.model = visual_model(path)
        self.data = mj.MjData(self.model)
        self.names = [
            self.model.body(i).name.casefold() for i in range(1, self.model.nbody)
        ]
        self.renderer = mj.Renderer(self.model, height=552, width=1248)
        print(f"T1 visuals | {self.model.nmesh} meshes | {path}", flush=True)

    def render(self, names, poses, boxes, goal, parts=1, touching=()):
        if self.renderer is None:
            self._open()
        indices = {str(n).split("/")[-1].casefold(): i for i, n in enumerate(names)}
        missing = set(self.names) - indices.keys()
        if missing:
            raise ValueError(f"Missing T1 poses for {sorted(missing)}")
        rows = np.asarray(poses)[[indices[n] for n in self.names]]
        if (
            not np.isfinite(rows).all()
            or (np.linalg.norm(rows[:, 3:], axis=1) < 1.0e-7).any()
        ):
            raise ValueError("Invalid T1 visual link pose")
        self.data.mocap_pos[:] = rows[:, :3]
        self.data.mocap_quat[:] = rows[:, [6, 3, 4, 5]]
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = rows[0, :3] + [0.42, 0, -0.14]
        self.renderer.update_scene(self.data, camera=self.camera)
        scene = self.renderer.scene
        for i, (x, y, hx, hy, h) in enumerate(boxes):
            if h <= 0:
                continue
            color = (
                (1, 0.05, 0.15, 1) if i // parts in touching else (0.99, 0.36, 0.10, 1)
            )
            _overlay(
                scene, mj.mjtGeom.mjGEOM_BOX, [hx, hy, h / 2], [x, y, h / 2], color
            )
        _overlay(
            scene,
            mj.mjtGeom.mjGEOM_CYLINDER,
            [0.14, 0.001, 0],
            [*goal[:2], 0.002],
            [0.1, 0.96, 0.67, 0.68],
        )
        return Image.fromarray(self.renderer.render())

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
