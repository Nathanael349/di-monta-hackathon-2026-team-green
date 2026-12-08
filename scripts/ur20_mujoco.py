"""
Write data/ur20_mujoco/ur20.xml (MuJoCo) from the UR20 of ROS's ur_description, Universal Robots'
own CAD: the textured visual meshes for the picture, the collision meshes for contacts.

`make mujoco-model` runs both steps: the ROS image (docs/ros_docker.md) copies ur20.urdf and the
meshes into data/ur20_mujoco/, then this script converts them in the venv (`sim` extra). MuJoCo
cannot read the visual meshes (Collada), so each part is converted to OBJ files that keep their
texture coordinates. Arm only: no gripper, camera or actuators.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from team_solution.geometry import fk_matrix

OUT = Path("data/ur20_mujoco")
VISUAL = OUT / "visual"
TEXTURE = "UR20_DIFF_8bit_2K.png"  # one texture for every part

urdf_file = OUT / "ur20.urdf"
if not urdf_file.exists() or not (VISUAL / TEXTURE).exists():
    raise SystemExit(f"no {urdf_file} or {VISUAL}: run `make mujoco-model` (needs Docker)")
urdf = urdf_file.read_text()

# 1. kinematics, inertia and collision meshes, straight from the URDF
mesh_path = "package://ur_description/meshes/ur20/collision/"
options = '<mujoco><compiler discardvisual="true" fusestatic="false" balanceinertia="true"/>'
head, tail = urdf.replace(mesh_path, "").split("<robot", 1)
tag, body = tail.split(">", 1)
model = mujoco.MjModel.from_xml_string(
    f"{head}<robot{tag}>{options}</mujoco>{body}",
    {p.name: p.read_bytes() for p in OUT.glob("*.stl")},
)
mujoco.mj_saveLastXML(str(OUT / "ur20.xml"), model)
spec = mujoco.MjSpec.from_file(str(OUT / "ur20.xml"))
for b in spec.bodies:
    for g in b.geoms:  # collision meshes: contacts only, hidden in the viewer (group 3)
        g.group, g.rgba = 3, [0.5, 0.5, 0.5, 0.3]


# 2. the visual CAD: every <visual> of the URDF, as textured OBJ parts on its link
def rpy_quat(rpy) -> np.ndarray:
    r, p, y = rpy
    rot = (
        trimesh.transformations.rotation_matrix(y, [0, 0, 1])
        @ trimesh.transformations.rotation_matrix(p, [0, 1, 0])
        @ trimesh.transformations.rotation_matrix(r, [1, 0, 0])
    )
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot[:3, :3].ravel())
    return quat


def write_obj(path: Path, mesh) -> None:
    """Positions, texture coordinates and normals, one of each per vertex (the shared PNG)."""
    uv = mesh.visual.uv
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv]
    lines += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in mesh.vertex_normals]
    lines += ["f " + " ".join(f"{i}/{i}/{i}" for i in face + 1) for face in mesh.faces]
    path.write_text("\n".join(lines) + "\n")


spec.add_texture(name="ur20", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"visual/{TEXTURE}")
material = spec.add_material(name="ur20")
material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ur20"
parts = 0
for link in ET.fromstring(urdf).iter("link"):
    for visual in link.findall("visual"):
        dae = visual.find("geometry/mesh").get("filename").rsplit("/", 1)[-1]
        origin = visual.find("origin")
        xyz = [float(v) for v in (origin.get("xyz") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy") if origin is not None else "0 0 0").split()]
        scene = trimesh.load(VISUAL / dae, force="scene")
        for i, mesh in enumerate(scene.dump()):  # sub-meshes, scene transforms applied
            name = f"{dae[:-4]}_{i}"
            obj = VISUAL / f"{name}.obj"
            write_obj(obj, mesh)
            spec.add_mesh(name=f"vis_{name}", file=f"visual/{obj.name}")
            spec.body(link.get("name")).add_geom(
                name=f"vis_{name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"vis_{name}",
                material="ur20",
                pos=xyz,
                quat=rpy_quat(rpy),
                contype=0,
                conaffinity=0,
                group=1,
                mass=0,
                density=0,
            )
            parts += 1
(OUT / "ur20.xml").write_text(spec.to_xml())

# 3. check: the flange must be where our own kinematics puts it, in the controller's Base frame
model = mujoco.MjModel.from_xml_path(str(OUT / "ur20.xml"))
data = mujoco.MjData(model)
worst = 0.0
for q in np.random.default_rng(0).uniform(-np.pi, np.pi, (100, 6)):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    base, tool = data.body("base"), data.body("tool0")
    p = base.xmat.reshape(3, 3).T @ (tool.xpos - base.xpos)
    worst = max(worst, float(np.linalg.norm(p - fk_matrix(q)[:3, 3])))
print(
    f"{OUT / 'ur20.xml'}: {model.nq} joints, {parts} CAD parts, "
    f"differs from geometry.fk by {worst * 1000:.2f} mm"
)
assert worst < 0.002, "model does not match our kinematics"
