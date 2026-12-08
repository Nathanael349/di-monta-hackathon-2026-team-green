# ruff: noqa: E501
"""
Write the Gazebo twin of the cell: world, robot description and module mesh, into gazebo/out/.

    .venv/bin/python gazebo/build.py                          door open on the catch, nut on
    .venv/bin/python gazebo/build.py --door 0                 door shut
    .venv/bin/python gazebo/build.py --dx 0.04 --yaw 3        machine moved / turned (misalignment)
    .venv/bin/python gazebo/build.py --lean 4 --lean-to side  which way the cabinet leans
    .venv/bin/python gazebo/build.py --mount                  plate plumb, the 4 deg in the mount
    .venv/bin/python gazebo/build.py --jaws                   custom removal fingers on the gripper

Door, cabinet, table, tool and camera come from team_solution/cell_model.py (read, not edited),
so both simulations use the same numbers. What is a guess there is a guess here.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import latch_arm  # noqa: E402
import module_physics as mp  # noqa: E402

from team_solution import cell_model as c  # noqa: E402

OUT = ROOT / "gazebo/out"
IN_CONTAINER = "/ws/gazebo/out"
BACK = mp.BACK
MID = BACK + mp.HALF
PIN_H, LIP_R, NOTCH = 1.59, 0.004, 0.006
CATCH_SPRING = 150.0
CAMERA = dict(width=1280, height=720, rate=15, near=0.4, far=6.0, noise=0.004)  # D455-like


# --------------------------------------------------------------------------------- small maths


def rpy(r: np.ndarray) -> list[float]:
    """Roll, pitch, yaw (SDF/URDF convention) of a rotation matrix."""
    return [
        float(np.arctan2(r[2, 1], r[2, 2])),
        float(-np.arcsin(np.clip(r[2, 0], -1, 1))),
        float(np.arctan2(r[1, 0], r[0, 0])),
    ]


def mat(quat) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, float))
    return out.reshape(3, 3)


def pose(pos, r=None) -> str:
    r = np.eye(3) if r is None else r
    return " ".join(f"{v:.6f}" for v in [*pos, *rpy(r)])


def about(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


# --------------------------------------------------------------------------------- SDF pieces


def box_inertia(mass, size) -> str:
    x, y, z = size
    return (
        f"<mass>{mass}</mass><inertia><ixx>{mass * (y * y + z * z) / 12:.5f}</ixx><iyy>{mass * (x * x + z * z) / 12:.5f}</iyy>"
        f"<izz>{mass * (x * x + y * y) / 12:.5f}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>"
    )


# Collision groups: two shapes touch only if their masks share a bit (the robot touches all).
# The door must not touch its own cabinet; the sprung wedge must not touch the arm it slides in.
SOLID, DOOR, MODULE, WEDGE, CABINET = 0x04, 0x02, 0x06, 0x02, 0x08
HOOK = 0x10  # notches and the module's top pins touch only each other: they lie inside its outline


def surface(mu: float, mask: int) -> str:
    return (
        f"<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction>"
        f"<contact><collide_bitmask>{mask}</collide_bitmask></contact></surface>"
    )


def shape(name, geometry, at, colour, mu=0.3, collide=True, visible=True, mask=SOLID) -> str:
    out = ""
    if visible:
        out += (
            f'<visual name="{name}_v"><pose>{at}</pose><geometry>{geometry}</geometry>'
            f"<material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material></visual>"
        )
    if collide:
        out += f'<collision name="{name}_c"><pose>{at}</pose><geometry>{geometry}</geometry>{surface(mu, mask)}</collision>'
    return out


def box(size) -> str:
    return f"<box><size>{size[0]:.5f} {size[1]:.5f} {size[2]:.5f}</size></box>"


def mj_shape(m, i, name, offset=None, rot=None, **kw) -> str:
    """One MuJoCo geom as SDF, in the frame (offset, rot) its numbers are relative to."""
    kind = m.geom_type[i]
    p, r = np.array(m.geom_pos[i]), mat(m.geom_quat[i])
    if offset is not None:
        p, r = offset + rot @ p, rot @ r
    s = m.geom_size[i]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        g = box(2 * s)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        g = f"<cylinder><radius>{s[0]:.5f}</radius><length>{2 * s[1]:.5f}</length></cylinder>"
    else:
        return ""
    rgba = m.geom_rgba[i]
    colour = " ".join(f"{v:.2f}" for v in [*rgba[:3], 1])
    return shape(name, g, pose(p, r), colour, **kw)


def write_stl(path: Path, triangles: np.ndarray) -> None:
    data = np.zeros(len(triangles), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data["v"] = triangles
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    data["n"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(data)) + data.tobytes())


# --------------------------------------------------------------------------------- module


def module_mesh() -> None:
    """The scan at its real depth, in the door's frame (as cell_model places it on a shut door)."""
    raw = c.SCAN.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    tri = np.frombuffer(
        raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n
    )
    v = tri["v"].astype(float)
    lo = v.reshape(-1, 3).min(0)
    size = np.array([c.MODULE_SIZE[0], c.MODULE_SIZE[1], mp.SCAN_DEPTH])
    v = (v - lo) * (size / (v.reshape(-1, 3).max(0) - lo))
    # scan: x across, y down from the top, z out of the door
    top = c.DOOR_Z + c.MODULE_BOTTOM + size[1]
    out = np.stack(
        [v[..., 2] + BACK, -(c.MODULE_FROM_HINGE + v[..., 0] - size[0] / 2), top - v[..., 1]],
        axis=-1,
    )
    write_stl(OUT / "meshes/module.stl", out)


def module_boxes() -> list[tuple[np.ndarray, np.ndarray]]:
    """(centre, size) boxes that fill the module: coarse ones, and fine ones round the hole.

    Gazebo collides boxes far more reliably than a thin ring-shaped mesh. The clearance between the
    hole and the tube is a few mm, so the boxes there must follow the scan closely.
    """
    points = np.vstack(mp.parts()) + [BACK, 0, 0]
    from_tube = np.hypot(points[:, 1] + c.TUBE_FROM_HINGE, points[:, 2] - c.DOOR_Z - c.TUBE_H)
    near = from_tube < 0.115
    return _boxes(points[near], 0.006, 0.005, 3) + _boxes(points[~near], 0.02, 0.01, 12)


def _boxes(points: np.ndarray, column: float, row: float, least: int) -> list:
    """Columns across the module, runs of rows merged; each box spans only the scan's own points."""
    cols = np.floor((points[:, 1] + c.MODULE_FROM_HINGE) / column).astype(int)
    rows = np.floor((points[:, 2] - c.DOOR_Z - c.MODULE_BOTTOM) / row).astype(int)
    out = []
    for col in np.unique(cols):
        cells = {}
        for r in np.unique(rows[cols == col]):
            chosen = points[(cols == col) & (rows == r)]
            if len(chosen) > least:
                cells[r] = (chosen.min(0), chosen.max(0))
        run: list[int] = []

        def close(run, cells=cells):
            lo = np.min([cells[r][0] for r in run], axis=0)
            hi = np.max([cells[r][1] for r in run], axis=0)
            out.append(((lo + hi) / 2, np.maximum(hi - lo - 0.0012, 0.002)))  # a hair inside

        for r in sorted(cells):
            if run and (
                r != run[-1] + 1
                or np.abs(cells[r][1][:2] - cells[run[-1]][1][:2]).max() > 0.004
                or np.abs(cells[r][0][:2] - cells[run[-1]][0][:2]).max() > 0.004
            ):
                close(run)
                run = []
            run.append(r)
        if run:
            close(run)
    return out


# --------------------------------------------------------------------------------- world


def world(cfg: dict, args) -> str:
    with mp.true_depth():
        m, d = c.build(cfg=cfg)
    c.pose(m, d, c.HOME, 0.0)
    name = [m.geom(i).name for i in range(m.ngeom)]
    body = [m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]

    room = ""
    for i in range(m.ngeom):
        if (
            body[i] in ("world", "machine")
            and name[i].startswith("env_")
            and name[i] not in ("env_floor", "env_plate")
        ):
            j = m.geom_bodyid[i]
            offset = d.xpos[j] if body[i] != "world" else None
            rot = d.xmat[j].reshape(3, 3) if body[i] != "world" else None
            room += mj_shape(
                m, i, name[i], offset, rot, mu=0.6, mask=CABINET if body[i] == "machine" else SOLID
            )

    # the door's own frame, and the hinge
    door = m.body("door").id
    shut_p, shut_r = d.xpos[door].copy(), d.xmat[door].reshape(3, 3).copy()
    joint = m.joint("door_open").id
    axis_local, anchor_local = m.jnt_axis[joint].copy(), m.jnt_pos[joint].copy()
    c.pose(m, d, c.HOME, 90.0)
    r90 = d.xmat[door].reshape(3, 3)
    sense = 1.0 if np.allclose(r90, shut_r @ about(axis_local, np.pi / 2), atol=1e-3) else -1.0
    axis_local = axis_local * sense
    start = np.radians(args.door)
    turn = about(shut_r @ axis_local, start)
    anchor = shut_p + shut_r @ anchor_local
    door_r = turn @ shut_r
    door_p = anchor + turn @ (shut_p - anchor)

    geoms = ""
    for i in range(m.ngeom):
        if body[i] == "door" and name[i] not in ("env_bracket", "env_nut", "env_stud"):
            geoms += mj_shape(
                m, i, name[i], mu=0.3 if name[i].startswith("env_tube") else 0.5, mask=DOOR
            )
        if name[i] == "env_stud":  # shown only: the nut is a joint that is released
            geoms += mj_shape(m, i, name[i], collide=False)
    # bracket: an upward-open notch across the top, that the module's lip sits in
    stand_off = (PIN_H - c.MODULE_BOTTOM) * np.sin(np.radians(args.lean)) if args.mount else 0.0
    pin_x, floor = MID + stand_off, c.DOOR_Z + PIN_H - LIP_R
    gap = LIP_R + 0.0008
    mid_y = -(c.BRACKET[0] + c.BRACKET[1]) / 2
    for part, x0, x1, z0, z1 in (
        ("floor", 0.0, pin_x + gap + 0.005, floor - 0.008, floor),
        ("back", pin_x - gap - 0.006, pin_x - gap, floor, floor + NOTCH + 0.008),
        ("lip", pin_x + gap, pin_x + gap + 0.005, floor, floor + NOTCH),
    ):
        # only the two ends of the bracket reach out to the module: the middle stays open
        for end, y in enumerate((-c.BRACKET[0] - 0.012, -c.BRACKET[1] + 0.012)):
            geoms += shape(
                f"notch_{part}{end}",
                box((x1 - x0, 0.016, z1 - z0)),
                pose([(x0 + x1) / 2, y, (z0 + z1) / 2]),
                "0.8 0.8 0.85 1",
                mu=0.3,
                mask=HOOK,
            )
    geoms += shape(
        "bracket_bar",
        box((0.008, c.BRACKET[1] - c.BRACKET[0], 0.03)),
        pose([0.004, mid_y, floor - 0.025]),
        "0.6 0.6 0.65 1",
        collide=False,
    )

    w, h = c.DOOR_W, c.DOOR_H
    door_com = [-0.035, -w / 2, c.DOOR_Z + h / 2]
    closing = c.CLOSING_N * c.DOOR_W if args.mount else 0.0
    nut_joint = (
        ""
        if args.nut_off
        else """    <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
      <parent_link>door_link</parent_link><child_model>module</child_model><child_link>module_link</child_link>
      <detach_topic>/nut/detach</detach_topic><attach_topic>/nut/attach</attach_topic><output_topic>/nut/state</output_topic>
    </plugin>
"""
    )
    door_sdf = f"""
  <model name="door">
    <link name="door_link">
      <pose>{pose(door_p, door_r)}</pose>
      <inertial><pose>{pose(door_com)}</pose>{box_inertia(c.DOOR_MASS, (0.07, w, h))}</inertial>
      {geoms}
    </link>
    <joint name="door_open" type="revolute">
      <parent>world</parent><child>door_link</child>
      <pose>{pose(anchor_local)}</pose>
      <axis>
        <xyz>{axis_local[0]:.6f} {axis_local[1]:.6f} {axis_local[2]:.6f}</xyz>
        <limit><lower>{-start:.5f}</lower><upper>{np.radians(105) - start:.5f}</upper><effort>1000</effort></limit>
        <dynamics><damping>4</damping><friction>0.2</friction></dynamics>
      </axis>
    </joint>
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"><topic>/door/state</topic></plugin>
    <plugin filename="gz-sim-apply-joint-force-system" name="gz::sim::systems::ApplyJointForce"><joint_name>door_open</joint_name></plugin>
{nut_joint}  </model>"""

    # module: rides the door; in mount mode turned about its lip so the bottom starts near the plate
    mod_r, mod_p = door_r.copy(), door_p.copy()
    if args.mount:
        local = about([0, 1, 0], np.radians(args.lean))
        pivot = np.array([MID, 0.0, c.DOOR_Z + PIN_H])
        mod_r = door_r @ local
        mod_p = door_p + door_r @ (pivot + [stand_off, 0, 0]) - mod_r @ pivot
    if (
        args.nut_off
    ):  # settled: swung about the pins until it hangs plumb (Gazebo would never stop it)
        pivot = np.array([MID, 0.0, c.DOOR_Z + PIN_H])
        swung = mod_r @ about([0, 1, 0], -np.radians(args.lean))
        mod_p = mod_p + mod_r @ pivot - swung @ pivot
        mod_r = swung
    mod = f'<visual name="scan"><geometry><mesh><uri>file://{IN_CONTAINER}/meshes/module.stl</uri></mesh></geometry><material><ambient>0.15 0.45 0.3 1</ambient><diffuse>0.15 0.45 0.3 1</diffuse></material></visual>'
    for k, (centre, size) in enumerate(module_boxes()):
        mod += shape(f"part{k}", box(size), pose(centre), "0 0 0 1", visible=False, mask=MODULE)
    along_y = about([1, 0, 0], np.pi / 2)
    lip_h = c.DOOR_Z + PIN_H
    mod += shape(
        "top_lip",
        f"<cylinder><radius>{LIP_R}</radius><length>{c.BRACKET[1] - c.BRACKET[0] - 0.008:.4f}</length></cylinder>",
        pose([MID, mid_y, lip_h], along_y),
        "0.7 0.7 0.7 1",
        mask=HOOK,
    )
    size = (mp.SCAN_DEPTH * 0.7, c.MODULE_SIZE[0], c.MODULE_SIZE[1])
    com = [MID, -c.MODULE_FROM_HINGE, c.DOOR_Z + c.MODULE_BOTTOM + c.MODULE_SIZE[1] / 2]
    module_sdf = f"""
  <model name="module">
    <link name="module_link">
      <pose>{pose(mod_p, mod_r)}</pose>
      <inertial><pose>{pose(com)}</pose>{box_inertia(c.MODULE_MASS, size)}</inertial>
      {mod}
    </link>
  </model>"""

    # catch: arm off the table, sprung wedge under the open door
    k = latch_arm.catch(dict(cfg, door_open=90.0))
    middle = (k["mount"] + k["arm_end"]) / 2
    room += shape(
        "catch_arm", box((latch_arm.ARM, k["length"], latch_arm.ARM)), pose(middle), "0.8 0.2 0.2 1"
    )
    low = k["mount"][2] + latch_arm.ARM / 2 + 0.001
    height = float(k["door_bottom_z"] + latch_arm.OVERLAP - low)
    corners = np.array(
        [
            [x, y, z]
            for y in (-0.025, 0.025)
            for x, z in ((-0.07, 0.0), (0.0, 0.0), (0.0, height), (-0.07, height - 0.03))
        ]
    )
    faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    ]
    write_stl(OUT / "meshes/wedge.stl", np.array([[corners[i] for i in f] for f in faces]))
    wedge = f"<mesh><uri>file://{IN_CONTAINER}/meshes/wedge.stl</uri></mesh>"
    catch_sdf = (
        f"""
  <model name="catch">
    <link name="wedge">
      <pose>{pose([k["face"][0], k["face"][1], low])}</pose>
      <inertial>{box_inertia(0.15, (0.07, 0.05, 0.05))}</inertial>
      {shape("wedge", wedge, pose([0, 0, 0]), "1 0.55 0.1 1", mu=0.2, mask=WEDGE)}
    </link>
    <joint name="slide" type="prismatic">
      <parent>world</parent><child>wedge</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-0.035</lower><upper>0</upper><effort>200</effort></limit>
        <dynamics><spring_reference>0.02</spring_reference><spring_stiffness>{CATCH_SPRING}</spring_stiffness><damping>3</damping></dynamics>
      </axis>
    </joint>
  </model>"""
        if not args.no_catch
        else ""
    )

    systems = "".join(
        f'<plugin filename="gz-sim-{f}-system" name="gz::sim::systems::{n}">{extra}</plugin>'
        for f, n, extra in (
            ("physics", "Physics", ""),
            ("user-commands", "UserCommands", ""),
            ("scene-broadcaster", "SceneBroadcaster", ""),
            ("contact", "Contact", ""),
            ("apply-link-wrench", "ApplyLinkWrench", ""),
            ("sensors", "Sensors", "<render_engine>ogre2</render_engine>"),
        )
    )
    floor = shape(
        "floor",
        "<plane><normal>0 0 1</normal><size>8 8</size></plane>",
        pose([0, -0.5, c.FLOOR]),
        "0.6 0.6 0.62 1",
        mu=0.8,
    )
    return f"""<?xml version="1.0"?>
<!-- written by gazebo/build.py; door closer torque {closing:.1f} Nm is applied by gazebo/ctl.py -->
<sdf version="1.9">
<world name="cell">
  <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  {systems}
  <gravity>0 0 -9.81</gravity>
  <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 5 0 0 0</pose><diffuse>0.9 0.9 0.9 1</diffuse><direction>-0.3 -0.4 -0.9</direction></light>
  <light type="directional" name="fill"><cast_shadows>false</cast_shadows><pose>0 0 5 0 0 0</pose><diffuse>0.4 0.4 0.4 1</diffuse><direction>0.5 0.6 -0.5</direction></light>
  <scene><ambient>0.5 0.5 0.5 1</ambient><background>0.8 0.82 0.85 1</background></scene>
  <model name="room"><static>true</static><link name="l">{floor}{room}</link></model>
{door_sdf}
{module_sdf}
{catch_sdf}
</world>
</sdf>
"""


# --------------------------------------------------------------------------------- robot


def urdf_shape(name, geometry, p, r, colour) -> str:
    origin = f'<origin xyz="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" rpy="{" ".join(f"{v:.5f}" for v in rpy(r))}"/>'
    return (
        f'<visual>{origin}<geometry>{geometry}</geometry><material name="m_{name}"><color rgba="{colour}"/></material></visual>'
        f"<collision>{origin}<geometry>{geometry}</geometry></collision>"
    )


def urdf_inertial(mass, size, at=(0, 0, 0)) -> str:
    x, y, z = size
    return (
        f'<inertial><origin xyz="{at[0]} {at[1]} {at[2]}"/><mass value="{mass}"/><inertia ixx="{mass * (y * y + z * z) / 12:.6f}" '
        f'iyy="{mass * (x * x + z * z) / 12:.6f}" izz="{mass * (x * x + y * y) / 12:.6f}" ixy="0" ixz="0" iyz="0"/></inertial>'
    )


def jaw_boxes() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The two removal fingers (scripts/fingers.py) as boxes in the flange frame."""
    import cell_sim as s

    platform = s.PLATFORM
    mid = -s.CRANK * s.FLIP
    out = []
    for name, side in (("jawF", 1), ("jawB", -1)):
        face = mid + side * s.GAP / 2

        def add(part, x0, x1, y0, y1, z0, z1, name=name):
            out.append(
                (
                    f"{name}_{part}",
                    np.array([(x0 + x1) / 2, (y0 + y1) / 2, platform + (z0 + z1) / 2]),
                    np.array([x1 - x0, y1 - y0, z1 - z0]),
                )
            )

        add(
            "wall",
            *sorted((face, face + side * 0.006)),
            -0.05,
            0.05,
            s.LEDGE_TOP - 0.008,
            s.LEDGE_TOP + s.JAW_UP,
        )
        a, b = sorted((face, face - side * 0.015))
        add("bar", a, b, -0.05, 0.05, s.LEDGE_TOP - 0.008, s.LEDGE_TOP - 0.002)
        add("foot0", a, b, -0.05, -0.034, s.LEDGE_TOP - 0.008, s.LEDGE_TOP)
        add("foot1", a, b, 0.034, 0.05, s.LEDGE_TOP - 0.008, s.LEDGE_TOP)
        a, b = sorted((side * 0.025, face + side * 0.003))
        add("arm", a, b, -0.012, 0.012, 0.003, 0.010)
    return out


def robot(args) -> str:
    """UR20 + gripper + camera. No XML comments in it: the launcher reads it as YAML.

    The base is turned half round so that Gazebo's world is the controller's Base frame.
    """
    with mp.true_depth():
        m, d = c.build(cfg=c.settings())
    tool = m.body("tool0").id
    geoms, camera_at = "", None
    for i in range(m.ngeom):
        if m.geom_bodyid[i] != tool or m.geom(i).name == "socket":
            continue
        kind, s, p, r = m.geom_type[i], m.geom_size[i], m.geom_pos[i], mat(m.geom_quat[i])
        g = (
            f'<box size="{2 * s[0]} {2 * s[1]} {2 * s[2]}"/>'
            if kind == mujoco.mjtGeom.mjGEOM_BOX
            else f'<cylinder radius="{s[0]}" length="{2 * s[1]}"/>'
        )
        colour = "0.1 0.1 0.1 1" if m.geom(i).name == "camera" else "0.75 0.76 0.78 1"
        geoms += urdf_shape(m.geom(i).name, g, p, r, colour)
    cam = m.camera("wrist").id
    cam_r = mat(m.cam_quat[cam])
    forward, up = -cam_r[:, 2], cam_r[:, 1]  # MuJoCo cameras look along -z; Gazebo's along +x
    camera_at = (m.cam_pos[cam].copy(), np.column_stack([forward, np.cross(up, forward), up]))

    parts = [
        f'<link name="tool_link">{urdf_inertial(c.GRIPPER_MASS, (0.09, 0.06, 0.1), (0, 0, 0.08))}{geoms}</link>'
        '<joint name="tool_fix" type="fixed"><parent link="tool0"/><child link="tool_link"/></joint>'
    ]
    gazebo = ['<gazebo reference="tool_fix"><preserveFixedJoint>true</preserveFixedJoint></gazebo>']
    if args.jaws:
        boxes = "".join(
            urdf_shape(
                n, f'<box size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}"/>', p, np.eye(3), "1 0.55 0.1 1"
            )
            for n, p, s in jaw_boxes()
        )
        parts.append(
            f'<link name="jaws_link">{urdf_inertial(0.14, (0.1, 0.1, 0.08), (0, 0, 0.16))}{boxes}</link>'
            '<joint name="jaws_fix" type="fixed"><parent link="tool0"/><child link="jaws_link"/></joint>'
        )
        gazebo.append(
            '<gazebo reference="jaws_fix"><preserveFixedJoint>true</preserveFixedJoint></gazebo>'
        )
    else:
        c.pose(m, d, c.HOME, 90.0, grip=c.GRIP_MAX)
        for side in ("l", "r"):
            j = m.joint(f"finger_{side}").id
            b = m.jnt_bodyid[j]
            g = int(np.nonzero(m.geom_bodyid == b)[0][0])
            s = m.geom_size[g]
            at = m.body_pos[b]
            axis = m.jnt_axis[j]
            lo, hi = m.jnt_range[j]
            parts.append(
                f'<link name="finger_{side}_link">{urdf_inertial(0.05, 2 * s)}'
                f"{urdf_shape('finger', f'<box size={chr(34)}{2 * s[0]} {2 * s[1]} {2 * s[2]}{chr(34)}/>', m.geom_pos[g], mat(m.geom_quat[g]), '0.1 0.1 0.1 1')}</link>"
                f'<joint name="finger_{side}_joint" type="prismatic"><parent link="tool0"/><child link="finger_{side}_link"/>'
                f'<origin xyz="{at[0]} {at[1]} {at[2]}"/><axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>'
                f'<limit lower="{lo}" upper="{hi}" effort="140" velocity="0.2"/><dynamics damping="20"/></joint>'
            )
            gazebo.append(
                f'<gazebo><plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">'
                f"<joint_name>finger_{side}_joint</joint_name><topic>/gripper/finger_{side}</topic><p_gain>3000</p_gain><d_gain>60</d_gain>"
                f"<cmd_max>140</cmd_max><cmd_min>-140</cmd_min><initial_position>{hi}</initial_position></plugin></gazebo>"
            )
    p, r = camera_at
    hfov = 2 * np.arctan(np.tan(np.radians(c.CAMERA_FOVY) / 2) * CAMERA["width"] / CAMERA["height"])
    parts.append(
        '<link name="camera_link"><inertial><mass value="0.05"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial></link>'
        f'<joint name="camera_fix" type="fixed"><parent link="tool0"/><child link="camera_link"/><origin xyz="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" rpy="{" ".join(f"{v:.5f}" for v in rpy(r))}"/></joint>'
    )
    gazebo.append(
        '<gazebo reference="camera_fix"><preserveFixedJoint>true</preserveFixedJoint></gazebo>'
    )
    gazebo.append(
        f'<gazebo reference="camera_link"><sensor name="d455" type="rgbd_camera"><topic>camera</topic><update_rate>{CAMERA["rate"]}</update_rate>'
        f"<always_on>1</always_on><camera><horizontal_fov>{hfov:.4f}</horizontal_fov><image><width>{CAMERA['width']}</width><height>{CAMERA['height']}</height></image>"
        f"<clip><near>{CAMERA['near']}</near><far>{CAMERA['far']}</far></clip><noise><type>gaussian</type><stddev>{CAMERA['noise']}</stddev></noise></camera></sensor></gazebo>"
    )

    return f"""<?xml version="1.0"?>
<robot xmlns:xacro="http://wiki.ros.org/xacro" name="$(arg name)">
  <xacro:arg name="name" default="ur"/>
  <xacro:include filename="$(find ur_description)/urdf/ur_macro.xacro"/>
  <xacro:include filename="$(find ur_simulation_gz)/urdf/ur_gz.ros2_control.xacro"/>
  <xacro:arg name="ur_type" default="ur20"/>
  <xacro:arg name="tf_prefix" default=""/>
  <xacro:arg name="joint_limit_params" default="$(find ur_description)/config/$(arg ur_type)/joint_limits.yaml"/>
  <xacro:arg name="kinematics_params" default="$(find ur_description)/config/$(arg ur_type)/default_kinematics.yaml"/>
  <xacro:arg name="physical_params" default="$(find ur_description)/config/$(arg ur_type)/physical_parameters.yaml"/>
  <xacro:arg name="visual_params" default="$(find ur_description)/config/$(arg ur_type)/visual_parameters.yaml"/>
  <xacro:arg name="safety_limits" default="false"/>
  <xacro:arg name="safety_pos_margin" default="0.15"/>
  <xacro:arg name="safety_k_position" default="20"/>
  <xacro:arg name="simulation_controllers" default=""/>
  <xacro:arg name="ros_namespace" default=""/>
  <link name="world"/>
  <xacro:ur_robot name="$(arg name)" tf_prefix="$(arg tf_prefix)" parent="world"
      joint_limits_parameters_file="$(arg joint_limit_params)" kinematics_parameters_file="$(arg kinematics_params)"
      physical_parameters_file="$(arg physical_params)" visual_parameters_file="$(arg visual_params)"
      safety_limits="$(arg safety_limits)" safety_pos_margin="$(arg safety_pos_margin)" safety_k_position="$(arg safety_k_position)"
      force_abs_paths="true">
    <origin xyz="0 0 0" rpy="0 0 3.14159265358979"/>
  </xacro:ur_robot>
  <xacro:arg name="transmission_hw_interface" default=""/>
  <xacro:ur_ros2_control name="$(arg name)" tf_prefix="$(arg tf_prefix)" transmission_hw_interface="$(arg transmission_hw_interface)"
      initial_positions="${{dict(shoulder_pan_joint=0.0, shoulder_lift_joint=-1.5708, elbow_joint=1.5708, wrist_1_joint=-1.5708, wrist_2_joint=-1.5708, wrist_3_joint=0.0)}}"/>
  {"".join(parts)}
  {"".join(gazebo)}
  <gazebo>
    <plugin filename="gz_ros2_control-system" name="gz_ros2_control::GazeboSimROS2ControlPlugin">
      <parameters>$(arg simulation_controllers)</parameters>
      <ros><namespace>$(arg ros_namespace)</namespace></ros>
    </plugin>
  </gazebo>
</robot>
"""


def build(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--door", type=float, default=90.0, help="deg, how far open at the start")
    p.add_argument("--lean", type=float, default=4.0, help="deg")
    p.add_argument("--lean-to", choices=["side", "back"], default="side")
    p.add_argument(
        "--mount", action="store_true", help="plate plumb, the 4 deg is in the module's mount"
    )
    p.add_argument("--dx", type=float, default=0.0, help="m, machine moved in x")
    p.add_argument("--dy", type=float, default=0.0, help="m, machine moved in y")
    p.add_argument("--yaw", type=float, default=0.0, help="deg, machine turned")
    p.add_argument("--no-catch", action="store_true")
    p.add_argument("--nut-off", action="store_true", help="nut gone, module already hanging plumb")
    p.add_argument(
        "--jaws", action="store_true", help="custom removal fingers instead of the stock ones"
    )
    args = p.parse_args(argv)
    cfg = dict(c.settings())
    cfg["hinge_x"] += args.dx
    cfg["hinge_y"] += args.dy
    cfg["machine_yaw"] += args.yaw
    lean = 0.0 if args.mount else args.lean
    cfg["tilt_side_deg"] = lean if args.lean_to == "side" else 0.0
    cfg["tilt_back_deg"] = lean if args.lean_to == "back" else 0.0
    (OUT / "meshes").mkdir(parents=True, exist_ok=True)
    module_mesh()
    (OUT / "cell.sdf").write_text(world(cfg, args))
    (OUT / "robot.urdf.xacro").write_text(robot(args))
    closing = c.CLOSING_N * c.DOOR_W if args.mount else 0.0
    (OUT / "closing_torque.txt").write_text(f"{closing:.2f}\n")
    (OUT / "start_door_deg.txt").write_text(f"{args.door:.2f}\n")
    return args


if __name__ == "__main__":
    build()
    print(f"wrote {OUT}/cell.sdf, robot.urdf.xacro, meshes/")
