"""
Write data/ur20_mujoco/ur20.xml (MuJoCo) from the UR20 model of ROS's ur_description.
Run inside the container: `make mujoco-model`. Arm only: no gripper, camera or actuators.
"""

import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from team_solution.geometry import fk_matrix

SHARE = Path("/opt/ros/jazzy/share/ur_description")
OUT = Path("data/ur20_mujoco")

OUT.mkdir(parents=True, exist_ok=True)
urdf = subprocess.check_output(
    ["xacro", str(SHARE / "urdf/ur.urdf.xacro"), "name:=ur20", "ur_type:=ur20"], text=True
)
for mesh in (SHARE / "meshes/ur20/collision").glob("*.stl"):
    shutil.copy(mesh, OUT / mesh.name)
# plain file names: MuJoCo reads the STL collision meshes next to ur20.xml
urdf = urdf.replace("package://ur_description/meshes/ur20/collision/", "")
# The .dae visual meshes, which it cannot read, are discarded.
options = '<mujoco><compiler discardvisual="true" fusestatic="false" balanceinertia="true"/>'
head, tail = urdf.split("<robot", 1)
tag, body = tail.split(">", 1)
model = mujoco.MjModel.from_xml_string(
    f"{head}<robot{tag}>{options}</mujoco>{body}",
    {p.name: p.read_bytes() for p in OUT.glob("*.stl")},
)
mujoco.mj_saveLastXML(str(OUT / "ur20.xml"), model)

# check: the flange must be where our own kinematics puts it, in the controller's Base frame
model = mujoco.MjModel.from_xml_path(str(OUT / "ur20.xml"))
data = mujoco.MjData(model)
worst = 0.0
for q in np.random.default_rng(0).uniform(-np.pi, np.pi, (100, 6)):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    base, tool = data.body("base"), data.body("tool0")
    p = base.xmat.reshape(3, 3).T @ (tool.xpos - base.xpos)
    worst = max(worst, float(np.linalg.norm(p - fk_matrix(q)[:3, 3])))
print(f"{OUT / 'ur20.xml'}: {model.nq} joints, differs from geometry.fk by {worst * 1000:.2f} mm")
assert worst < 0.002, "model does not match our kinematics"
