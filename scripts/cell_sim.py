# ruff: noqa: E501
"""
The whole job in one physics simulation: UR20, table, leaning cabinet, door, catch, module on its
hooks, the two custom fingers and a stand. Gravity is vertical.

    .venv/bin/python scripts/cell_sim.py                 run every stage, print pass/fail
    .venv/bin/python scripts/cell_sim.py --view          the same, live in a window
    .venv/bin/python scripts/cell_sim.py --play          hands on: drag door and module yourself
    .venv/bin/python scripts/cell_sim.py --until swing   stop after a stage
    --mount     the 4 deg is in the module's mount (plate plumb) instead of the cabinet leaning

How it is modelled:
  arm      follows planned joint paths exactly (a stiff position-controlled arm); nothing the
           arm meets can push it off its path. The compliance is below the gripper: both fingers share
           one spring (K_TOOL), so contact forces come from that, not from a made-up servo.
  nut      a constraint that is switched off (no thread). The socket's push is applied to the door.
  door     opened by joining the fingertips to the handle (a grip that always holds); the latch
           and its paddle are NOT modelled. Gravity closes it; the sprung catch holds it.
  tools    stock fingers -> socket -> custom fingers are swapped between stages as if by hand.
  hooks    round pins on the module in upward-open notches: a GUESS (module side not visible).
Geometry is tape and photo (+-4 cm). Nothing here is tried on the machine.

Status 8 Dec 05:00, with the module at its real depth (see module_physics.SCAN_DEPTH):
  PASS  door, nut, swing, jaws (both causes of the 4 degrees)
  FAIL  remove: the module tips or rolls off the two fingers while drawn out, 7 to 17 Nm at every
        lean tried. module_physics (simpler tool, same fingers) passes: the two models disagree, so
        removal by these fingers is UNPROVEN.
  carry and place are therefore never reached. Carrying also failed before the depth correction.
The tube's height is a photo value: 5 mm higher and the module cannot swing free at all.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from team_solution import cell_model as c
from team_solution.geometry import ik, matrix_to_posture
from team_solution.sim_hw import SimHardware

sys.path.insert(0, str(Path(__file__).parent))
import carry as carry_plan  # noqa: E402
import latch_arm  # noqa: E402
import module_physics as mp  # noqa: E402

G = 9.81
LEAN_DEG = 4.0
DT = 0.001
SPEED = 0.35  # rad/s, planned joint speed (server max 1.0)
BLEND = 0.4  # s, smoothing of the joint trajectory
K_TOOL = mp.P().k_tool  # N/m, arm + gripper giving way together: the same guess as module_physics
LIFT, BEYOND = mp.P().lift, mp.P().beyond_deg  # push up (m), pull past plumb (deg): shared too
CRANK, LEDGE_TOP, JAW_UP, FLARE = 0.040, 0.020, 0.060, 0.012
PLATFORM = c.ADAPTER + c.QUICK_CHANGER + c.PLATFORM  # flange -> finger platform
LEDGE = PLATFORM + LEDGE_TOP  # flange -> under the module
PIN_H, PIN_R, NOTCH = 1.59, 0.004, 0.006
BACK = mp.BACK
GRIP_N = 0.0  # gripper force on the module's front and back, 0 = fingers stay at their set width
CARRY_TILT = (
    -3.0
)  # finger lean while drawing out (deg, - = module top towards the robot), as module_physics
CARRY_SPEED = 0.10  # rad/s while holding the module (it stands on the fingers like a pole)
REST_AT = 0.15  # where the stand holds the module, either side of its middle (m)
TUBE_DZ = 0.0  # the tube higher (+) or lower than the tape-and-photo value (m): the unknown that matters most
PAD_MU = 0.3  # friction of the finger faces on the module (bare printed plastic). GUESS
MAST = 0.0  # height of an extra back rest above the ledge (m), 0 = none (the printed design)
MAST_OFF = 0.010  # how far the back rest stands off the robot-side finger face (m)
JAW_HALF = 0.05  # half the fingers' width along the module's bottom (m), as printed
MU = mp.P().mu  # friction on everything the module meets. GUESS, shared with module_physics
MID = BACK + mp.HALF  # module mid-depth from the plate, fastened
GAP = float(np.diff(mp.profile(JAW_UP))[0]) + 2 * mp.P().jaw_play  # between the finger faces
NOTCH_AT = (c.BRACKET[0] + 0.012, c.BRACKET[1] - 0.012)  # from the hinge
CATCH_SPRING = 150.0  # N/m
ROBOT, ENV, MODULE, PIN = 1, 2, 4, 8  # contact bits
FLIP = (
    -1
)  # which way round the gripper is held for the removal: +1 camera on the robot's side of the
#            module, -1 camera on the door side. The two finger parts are mirrored to match.
STAGES = ("door", "nut", "swing", "jaws", "remove", "carry", "place")


def settings(mount: bool) -> dict:
    cfg = dict(c.settings(), tilt_back_deg=0.0, tilt_side_deg=0.0 if mount else LEAN_DEG)
    cfg["door_open"] = 90.0
    return cfg


def door_world(cfg, from_hinge, height, depth, door) -> np.ndarray:
    heading = np.radians(cfg["machine_yaw"] - 90 - door)
    return np.array(c.to_world(c.door_point(from_hinge, height, depth), cfg, heading))


def unit(v):
    return v / np.linalg.norm(v)


def fmt(v) -> str:
    return " ".join(f"{x:.6f}" for x in np.ravel(v))


# --------------------------------------------------------------------------------- world


def build(mount: bool = False):
    """cell_model's cell, edited as XML: cell_model itself is not changed."""
    cfg = settings(mount)
    base = c.ARM_XML.with_name("cell_sim.xml")
    with mp.true_depth():
        c.build(cfg=cfg, xml=base)
        flat, data = c.build(cfg=cfg)
    c.pose(flat, data, c.HOME, 0.0)
    door_body = data.body("door")
    shut_rot, shut_pos = door_body.xmat.reshape(3, 3).copy(), door_body.xpos.copy()

    tree = ET.parse(base)
    root = tree.getroot()
    world = root.find("worldbody")
    option = root.find("option")
    option.set("timestep", str(DT))
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    parents = {child: parent for parent in root.iter() for child in parent}
    bodies = {b.get("name"): b for b in root.iter("body")}
    door, module, tool = bodies["door"], bodies["module"], bodies["wrist_3_link"]

    # --- the module becomes a free body hanging on the door
    parents[module].remove(module)
    for g in module.findall("geom"):
        g.set("contype", str(MODULE))
        g.set("conaffinity", str(ROBOT | ENV))
        g.attrib.pop("mass", None)
        g.set("friction", "0.3 0.005 0.0001")
        g.set("solref", "0.004 1")
        g.set("rgba", "0.25 0.75 0.45 0.55")
    pin_x, pin_z = MID, c.DOOR_Z + PIN_H
    stand_off = 0.0
    if mount:  # plate plumb: the notches stand further out, the module starts 4 deg off vertical
        stand_off = (PIN_H - c.MODULE_BOTTOM) * np.sin(np.radians(LEAN_DEG))
    pin_x += stand_off
    w, h, _ = c.MODULE_SIZE
    t = mp.SCAN_DEPTH
    com = np.array([MID, -c.MODULE_FROM_HINGE, c.DOOR_Z + c.MODULE_BOTTOM + h / 2])
    inertia = [c.MODULE_MASS / 12 * (a * a + b * b) for a, b in ((w, h), (t, h), (t, w))]
    ET.SubElement(
        module, "inertial", pos=fmt(com), mass=str(c.MODULE_MASS), diaginertia=fmt(inertia)
    )
    for g in module.findall("geom"):
        g.set(
            "pos", fmt(np.array([float(v) for v in g.get("pos", "0 0 0").split()]) + [BACK, 0, 0])
        )
    for i, fh in enumerate(NOTCH_AT):
        ET.SubElement(
            module,
            "geom",
            name=f"pin{i}",
            type="cylinder",
            size=f"{PIN_R} 0.008",
            pos=fmt([MID, -fh, pin_z]),
            quat="0.7071068 0.7071068 0 0",
            contype=str(PIN),
            conaffinity="0",
            rgba="1 0.2 0.2 1",
            solref="0.004 1",
        )
    # place it on the SHUT door (the model's starting pose, which the nut constraint takes as its
    # reference); in mount mode turned about the pins, bottom towards the plate
    rot90, pos90 = shut_rot, shut_pos
    turn = np.radians(LEAN_DEG) if mount else 0.0
    local = np.array([[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]])
    pivot = np.array([MID, 0.0, pin_z])
    rot = rot90 @ local
    pos = pos90 + rot90 @ (pivot + [stand_off, 0, 0]) - rot @ pivot
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    module.set("pos", fmt(pos))
    module.set("quat", fmt(quat))
    module.insert(0, ET.Element("freejoint", name="module_free"))
    world.append(module)

    # --- door: upward-open notches, no bracket / stud collision with the module, hook site
    for g in door.findall("geom"):
        name = g.get("name", "")
        if name in ("env_bracket",):
            g.set("contype", "0")
            g.set("conaffinity", "0")
        if name.startswith(("env_stud", "env_nut", "nut", "stud")):
            g.set("contype", "0")
            g.set("conaffinity", str(ROBOT))
    floor = pin_z - PIN_R
    gap = PIN_R + 0.0006
    for i, fh in enumerate(NOTCH_AT):
        for part, lo, hi in (
            ("floor", (0.0, floor - 0.01), (pin_x + gap + 0.005, floor)),
            ("back", (pin_x - gap - 0.006, floor), (pin_x - gap, floor + NOTCH + 0.008)),
            ("lip", (pin_x + gap, floor), (pin_x + gap + 0.005, floor + NOTCH)),
        ):
            size = [(hi[0] - lo[0]) / 2, 0.002, (hi[1] - lo[1]) / 2]
            mid = [(hi[0] + lo[0]) / 2, -fh, (hi[1] + lo[1]) / 2]
            ET.SubElement(
                door,
                "geom",
                name=f"notch_{part}{i}",
                type="box",
                size=fmt(size),
                pos=fmt(mid),
                contype="0",
                conaffinity=str(PIN),
                rgba="0.8 0.8 0.85 1",
                solref="0.004 1",
                mass="0",
            )
    handle = c.door_point(c.DOOR_W + c.HANDLE_SIZE[1] / 2, c.LOCK_H, -c.HANDLE_DEPTH)
    ET.SubElement(door, "site", name="hook_handle", pos=fmt(handle), size="0.01")
    for j in door.findall("joint"):
        j.set("damping", "4")

    # --- tool: hook point, camera stays, two sprung fingers
    flange = bodies.get("tool0", tool)
    ET.SubElement(flange, "site", name="hook_tip", pos=f"0 0 {c.FINGERTIP}", size="0.008")
    mid_x = -CRANK * FLIP
    # one compliant body for both fingers: the 2FG7 holds their spacing, the arm is what gives
    body = ET.SubElement(flange, "body", name="jaws", pos=fmt([0, 0, PLATFORM]), gravcomp="1")
    for jname, kind, axis, stiff, damp in (
        ("jaws_x", "slide", "1 0 0", K_TOOL, 130),
        ("jaws_z", "slide", "0 0 1", K_TOOL, 130),
        ("jaws_pitch", "hinge", "0 1 0", 500, 4),
    ):
        ET.SubElement(
            body,
            "joint",
            name=jname,
            type=kind,
            axis=axis,
            stiffness=str(stiff),
            damping=str(damp),
            armature="0.02",
        )
    ET.SubElement(body, "inertial", pos="0 0 0.01", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
    jaws = body
    for name, side in (("jawF", 1), ("jawB", -1)):
        platform_x = side * 0.025
        body = ET.SubElement(jaws, "body", name=name, pos="0 0 0", gravcomp="1")
        ET.SubElement(
            body,
            "joint",
            name=f"{name}_close",
            type="slide",
            axis=f"{-side} 0 0",
            range="-0.001 0.019",
            limited="true",
            damping="200",
            armature="0.05",
        )
        ET.SubElement(body, "inertial", pos="0 0 0.04", mass="0.07", diaginertia="1e-4 1e-4 1e-4")
        face = mid_x + side * GAP / 2

        def box(suffix, x0, x1, y0, y1, z0, z1, quat_=None, name=name, body=body):
            attrs = dict(
                name=f"{name}_{suffix}",
                type="box",
                size=fmt([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]),
                pos=fmt([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]),
                contype="0",
                conaffinity="0",
                rgba="1 0.55 0.1 1",
                solref="0.004 1",
                mass="0",
                friction=f"{PAD_MU} 0.005 0.0001",
                solimp="0.95 0.99 0.0005 0.5 2",
            )
            if quat_:
                attrs["quat"] = quat_
            ET.SubElement(body, "geom", attrs)

        lo, hi = sorted((face, face + side * 0.006))
        box("wall", lo, hi, -JAW_HALF, JAW_HALF, LEDGE_TOP - 0.008, LEDGE_TOP + JAW_UP)
        a, b = sorted((face, face - side * 0.015))
        box("bar", a, b, -JAW_HALF, JAW_HALF, LEDGE_TOP - 0.008, LEDGE_TOP - 0.002)
        for k, (y0, y1) in enumerate(
            ((-JAW_HALF, -JAW_HALF + 0.016), (JAW_HALF - 0.016, JAW_HALF))
        ):
            box(f"foot{k}", a, b, y0, y1, LEDGE_TOP - 0.008, LEDGE_TOP)
        xc = face + side * (FLARE / 2 + 0.0015)
        zc = LEDGE_TOP + JAW_UP + FLARE / 2
        half = FLARE / np.sqrt(2)
        angle = side * np.pi / 8
        box(
            "lead",
            xc - 0.0015,
            xc + 0.0015,
            -JAW_HALF,
            JAW_HALF,
            zc - half,
            zc + half,
            quat_=fmt([np.cos(angle), 0, np.sin(angle), 0]),
        )
        if (
            side == -1 and MAST
        ):  # a thin back rest up the robot side, standing off the module's face
            x0, x1 = sorted((face + side * MAST_OFF, face + side * (MAST_OFF + 0.006)))
            box("mast", x0, x1, -0.03, 0.03, LEDGE_TOP + JAW_UP, LEDGE_TOP + MAST)
            x0, x1 = sorted((face, face + side * (MAST_OFF + 0.006)))
            box("mastfoot", x0, x1, -0.03, 0.03, LEDGE_TOP + JAW_UP - 0.006, LEDGE_TOP + JAW_UP)
        a, b = sorted((platform_x, face + side * 0.003))
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_arm",
            type="box",
            size=fmt([(b - a) / 2, 0.012, 0.0035]),
            pos=fmt([(a + b) / 2, 0, 0.0065]),
            contype="0",
            conaffinity="0",
            rgba="1 0.55 0.1 1",
            mass="0",
        )

    # --- catch: arm from the table and a sprung wedge
    k = latch_arm.catch(dict(cfg, **({} if not mount else {})))
    mid = (k["mount"] + k["arm_end"]) / 2
    ET.SubElement(
        world,
        "geom",
        name="env_catcharm",
        type="box",
        size=fmt([latch_arm.ARM / 2, k["length"] / 2, latch_arm.ARM / 2]),
        pos=fmt(mid),
        contype="0",
        conaffinity=str(ROBOT),
        rgba="0.8 0.2 0.2 1",
    )
    top = k["door_bottom_z"] + latch_arm.OVERLAP
    low = k["mount"][2] + latch_arm.ARM / 2
    height = top - low
    verts = []
    for y in (-0.025, 0.025):
        for x, z in ((-0.07, 0.0), (0.0, 0.0), (0.0, height), (-0.07, height - 0.03)):
            verts += [x, y, z]
    asset = root.find("asset")
    ET.SubElement(asset, "mesh", name="wedge", vertex=fmt(verts))
    wedge = ET.SubElement(world, "body", name="catch", pos=fmt([k["face"][0], k["face"][1], low]))
    ET.SubElement(
        wedge,
        "joint",
        name="catch_slide",
        type="slide",
        axis="0 0 1",
        range="-0.035 0",
        limited="true",
        stiffness=str(CATCH_SPRING),
        springref="0.02",
        damping="3",
    )
    ET.SubElement(
        wedge,
        "geom",
        name="catch_wedge",
        type="mesh",
        mesh="wedge",
        mass="0.08",
        contype=str(ROBOT),
        conaffinity=str(ENV),
        rgba="1 0.55 0.1 1",
        friction="0.2 0.005 0.0001",
        solref="0.003 1",
        solimp="0.98 0.995 0.0005 0.5 2",
        priority="1",
    )

    # MuJoCo takes the LARGER friction of the two geoms: give every geom the module can meet the
    # same value as module_physics, or the default of 1.0 wins
    friction, solimp = f"{MU} 0.005 0.0001", "0.95 0.99 0.0005 0.5 2"
    for g in door.findall("geom"):
        g.set("friction", friction)
        if g.get("name", "").startswith(("notch", "env_tube")):
            g.set("solimp", solimp)
            g.set("solref", "0.004 1")
    for g in module.findall("geom"):
        g.set("friction", friction)

    actuators = root.find("actuator")
    for name in ("jawF", "jawB"):
        ET.SubElement(
            actuators,
            "position",
            name=f"{name}_close",
            joint=f"{name}_close",
            kp="20000",
            forcerange="-140 140",
        )

    for g in door.findall("geom"):
        if g.get("name", "").startswith("env_tube"):
            x, y, z = (float(v) for v in g.get("pos").split())
            g.set("pos", fmt([x, y, z + TUBE_DZ]))

    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    ET.SubElement(
        contact, "exclude", body1="world", body2="catch"
    )  # the wedge slides into its own arm

    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    # the 2FG7's fingers are geared together: they stay centred on the gripper axis
    ET.SubElement(
        equality, "joint", name="geared", joint1="jawF_close", joint2="jawB_close", solref="0.004 1"
    )
    ET.SubElement(equality, "weld", name="nut", body1="module", body2="door", solref="0.004 1")
    ET.SubElement(
        equality,
        "connect",
        name="hook",
        site1="hook_tip",
        site2="hook_handle",
        solref="0.02 1",
        active="false",
    )
    path = c.ARM_XML.with_name("cell_sim_full.xml")
    tree.write(path)
    return path, cfg, (shut_rot, shut_pos)


# --------------------------------------------------------------------------------- stand


def add_stand(path: Path, pose: dict) -> None:
    """Two supports under the module's bottom, clear of the fingers, and a backrest."""
    tree = ET.parse(path)
    world = tree.getroot().find("worldbody")
    pts = np.vstack(mp.parts())
    off = pts[:, 1] + c.MODULE_FROM_HINGE  # along the width, from the middle
    height = pts[:, 2] - c.DOOR_Z - c.MODULE_BOTTOM
    across, out, bottom = pose["across"], pose["out"], pose["bottom"]
    rot = np.column_stack([out, across, [0, 0, 1.0]])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    floor_z = -c.TABLE_H - c.BASE_PLATE
    # two rails under the module, clear of the fingers and the wrist below them; they are held by a
    # crossbar and one column on the far side of the module
    tops = []
    for i, side in enumerate((-1, 1)):
        near = np.abs(off - side * REST_AT) < 0.015
        tops.append(bottom[2] + float(height[near].min()) - 0.001)

    def block(name, centre, half):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            size=fmt(half),
            pos=fmt(centre),
            quat=fmt(quat),
            rgba="0.5 0.4 0.3 1",
            contype=str(ENV),
            conaffinity=str(ROBOT),
            solref="0.004 1",
            friction="0.5 0.005 0.0001",
        )

    for i, side in enumerate((-1, 1)):
        centre = bottom + across * side * REST_AT + out * 0.07
        block(f"env_stand{i}", [centre[0], centre[1], tops[i] - 0.012], [0.12, 0.012, 0.012])
    far = bottom + out * 0.19
    low_top = min(tops) - 0.024
    block("env_stand2", [far[0], far[1], low_top], [0.012, REST_AT + 0.012, 0.012])
    block(
        "env_stand3",
        [far[0], far[1], (low_top + floor_z) / 2],
        [0.025, 0.025, (low_top - floor_z) / 2],
    )
    # one back bar, on the side the module already leans towards; it is only 3 degrees off plumb, so
    # it settles against the bar and stays
    bar = bottom + out * 0.065 + [0, 0, 0.30]
    block("env_rail0", bar, [0.012, 0.17, 0.012])
    post = bottom + out * 0.19
    block("env_rail1", [post[0], post[1], bottom[2] + 0.15], [0.012, 0.012, 0.15])
    block(
        "env_rail2", [(bar[0] + post[0]) / 2, (bar[1] + post[1]) / 2, bar[2]], [0.065, 0.012, 0.012]
    )
    tree.write(path)


# --------------------------------------------------------------------------------- sim


class Stop(Exception):  # noqa: N818  the viewer window was closed
    pass


class Sim:
    def __init__(self, path: Path, cfg: dict, mount: bool):
        self.cfg, self.mount = cfg, mount
        self.m = mujoco.MjModel.from_xml_path(str(path))
        m = self.m
        self.d = mujoco.MjData(m)
        self.plan = mujoco.MjData(m)
        self.arm_q = [m.joint(f"{j}_joint").qposadr[0] for j in c.JOINTS]
        self.arm_v = [m.joint(f"{j}_joint").dofadr[0] for j in c.JOINTS]
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        # The arm is driven by writing its joints. Its servos and joint damping must be OFF and the
        # joints practically immovable, or inside each step they brake the arm and the contact solver
        # throws whatever the fingers hold sideways, in proportion to speed.
        for j in c.JOINTS:
            act = m.actuator(j).id
            m.actuator_gainprm[act] = 0
            m.actuator_biasprm[act] = 0
        m.dof_damping[self.arm_v] = 0
        m.dof_frictionloss[self.arm_v] = 0
        m.dof_armature[self.arm_v] = 1e5
        self.module = m.body("module").id
        self.door_adr = m.joint("door_open").qposadr[0]
        self.q = np.array(c.HOME, float)
        self.log: list[dict] = []
        self.hits: dict[str, float] = {}
        self.state = "start"
        self.catch_adr = m.joint("catch_slide").qposadr[0]
        self.peak_catch = 0.0
        self.blocked: Counter = Counter()
        self.carried = (
            None  # (position, rotation) of the module relative to the flange, while planning
        )
        self.keep_from: tuple = ("env_module",)
        self.clearance = 0.0  # extra room to keep from the module while moving between places (m)
        self.module_geoms = [
            i for i, name in enumerate(self.names) if name.startswith("env_module")
        ]
        self.window = None
        self.peak_finger = 0.0
        self.peak_spring = 0.0
        self.hook = SimHardware()
        self.server_refusals: list[str] = []
        for name in ("finger_l", "finger_r"):
            m.actuator(name).forcerange = [-40, 40]
        self.tool("stock")
        closing = c.CLOSING_N * c.DOOR_W if mount else 0.0
        self.d.ctrl[m.actuator("door_closer").id] = -closing
        self.reset()

    def reset(self) -> None:
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm_q] = self.q
        d.qpos[self.door_adr] = 0.0
        for name in ("finger_l", "finger_r"):
            d.joint(name).qpos = 0.03
            d.actuator(name).ctrl = 0.03
        d.eq_active[m.equality("nut").id] = 1
        self.d.ctrl[m.actuator("door_closer").id] = -(c.CLOSING_N * c.DOOR_W if self.mount else 0.0)
        # the door starts shut: carry the module round with it
        mujoco.mj_forward(m, d)
        self.shut_module()

    def shut_module(self) -> None:
        """Move the free module from its door-at-90 placement to the shut door."""
        self.carry_module(self.d)
        mujoco.mj_forward(self.m, self.d)

    def carry_module(self, d) -> None:
        """Put the module where it sits on the door as it stands in `d`."""
        m = self.m
        adr = m.joint("module_free").qposadr[0]
        door = d.body("door")
        c90 = mujoco.MjData(m)
        c90.qpos[self.door_adr] = 0.0  # the starting pose
        mujoco.mj_kinematics(m, c90)
        r90 = c90.body("door").xmat.reshape(3, 3)
        p90 = c90.body("door").xpos
        rot0 = np.zeros(9)
        mujoco.mju_quat2Mat(rot0, m.qpos0[adr + 3 : adr + 7])
        rel_rot = r90.T @ rot0.reshape(3, 3)
        rel_pos = r90.T @ (m.qpos0[adr : adr + 3] - p90)
        rot = door.xmat.reshape(3, 3) @ rel_rot
        d.qpos[adr : adr + 3] = door.xpos + door.xmat.reshape(3, 3) @ rel_pos
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        d.qpos[adr + 3 : adr + 7] = quat

    # --- tools -------------------------------------------------------------------

    def tool(self, which: str) -> None:
        """'stock' fingers, 'socket', or the custom 'jaws'. Swapped as if by hand."""
        m = self.m
        for i, name in enumerate(self.names):
            on = None
            if name.startswith("jaw"):
                on = which == "jaws"
                if not name.endswith("_arm"):
                    m.geom_contype[i], m.geom_conaffinity[i] = (
                        (ROBOT, ENV | MODULE) if on else (0, 0)
                    )
            elif name in ("finger_l", "finger_r"):
                on = which == "stock"
                m.geom_contype[i], m.geom_conaffinity[i] = (ROBOT, ENV | ROBOT) if on else (0, 0)
            elif name == "socket":
                on = which == "socket"
            if on is not None:
                m.geom_rgba[i][3] = 1.0 if on else 0.0
        for b in range(m.nbody):  # the broad phase keeps a per-body copy of the contact bits
            geoms = (
                range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                if m.body_geomnum[b]
                else []
            )
            bits = (
                np.bitwise_or.reduce([m.geom_contype[g] for g in geoms]) if m.body_geomnum[b] else 0
            )
            aff = (
                np.bitwise_or.reduce([m.geom_conaffinity[g] for g in geoms])
                if m.body_geomnum[b]
                else 0
            )
            m.body_contype[b], m.body_conaffinity[b] = bits, aff
        self.which = which

    # --- reading the world -------------------------------------------------------

    def grip(self, force: float) -> None:
        """Close the custom fingers on the module with `force` newtons each; 0 opens them."""
        for name in ("jawF_close", "jawB_close"):
            act = self.m.actuator(name).id
            self.m.actuator_forcerange[act] = [-force, force] if force else [-140, 140]
            self.d.ctrl[act] = 0.01 if force else 0.0

    def on_fingers(self) -> np.ndarray:
        """Where the module's bottom sits compared with where the fingers should hold it (mm).

        (front-back, sideways, up) in the fingers' own frame.
        """
        rot = self.d.body("jaws").xmat.reshape(3, 3)
        near, far = mp.profile(JAW_UP)
        bottom = self.module_point((near + far) / 2, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM)
        local = rot.T @ (bottom - self.d.body("jaws").xpos)
        return (local - [-CRANK * FLIP, 0, LEDGE_TOP]) * 1000

    def module_tilt(self) -> float:
        """Angle of the module from TRUE vertical about the door's width axis (deg), + bottom out."""
        up = self.d.xmat[self.module].reshape(3, 3)[:, 2]
        out = self.outward()
        return float(np.degrees(np.arctan2(-(up @ out), up[2])))

    def outward(self) -> np.ndarray:
        """Horizontal direction from the door's plate towards the side the robot works on."""
        r = self.d.body("door").xmat.reshape(3, 3)
        v = r[:, 0].copy()
        v[2] = 0
        return unit(v)

    def door_angle(self) -> float:
        return float(np.degrees(self.d.qpos[self.door_adr]))

    def module_point(self, depth: float, from_hinge: float, height: float) -> np.ndarray:
        """Where a point given in fastened door-frame terms is now."""
        local = np.array([depth, -from_hinge, c.DOOR_Z + height])
        return self.d.xpos[self.module] + self.d.xmat[self.module].reshape(3, 3) @ local

    def pins_up(self) -> list[float]:
        """Each pin's height above its notch floor, measured in the door's frame (mm)."""
        r = self.d.body("door").xmat.reshape(3, 3)
        p = self.d.body("door").xpos
        floor = c.DOOR_Z + PIN_H - PIN_R
        return [
            float(((r.T @ (self.d.geom(f"pin{i}").xpos - p))[2] - PIN_R - floor) * 1000)
            for i in range(2)
        ]

    def finger_moments(self) -> dict:
        origin = {}
        rot = self.d.body("jaws").xmat.reshape(3, 3)
        total = {"jawF": np.zeros(3), "jawB": np.zeros(3)}
        f = np.zeros(6)
        for name, side in (("jawF", 1), ("jawB", -1)):
            origin[name] = self.d.body(name).xpos + rot[:, 0] * side * 0.025
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            a, b = self.names[con.geom1], self.names[con.geom2]
            for name, first in ((a, True), (b, False)):
                key = name[:4]
                if key in total:
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    force = con.frame.reshape(3, 3).T @ f[:3]
                    force = -force if first else force
                    total[key] += np.cross(con.pos - origin[key], force)
        return {k: float(np.linalg.norm(v)) for k, v in total.items()}

    def unwanted(self) -> None:
        """Record contacts nothing should have: arm, gripper or camera on the cell or module."""
        f = np.zeros(6)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            a, b = self.names[con.geom1], self.names[con.geom2]
            for x, y in ((a, b), (b, a)):
                bx = self.m.geom_contype[con.geom1 if x == a else con.geom2]
                travelling = self.state.startswith(("jaws: to", "door: approach", "nut: approach"))
                arm = bx == ROBOT and (travelling or not x.startswith(("jaw", "catch", "finger")))
                target = y.startswith(("env_", "shell", "module"))
                if (
                    arm
                    and target
                    and con.dist < -0.002
                    and not y.startswith(
                        ("env_handle", "env_edge", "env_cam", "env_nut", "env_stud")
                    )
                ):
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    key = f"{self.state}: {y.removeprefix('env_').rstrip('0123456789')}"
                    self.hits[key] = max(self.hits.get(key, 0.0), float(abs(f[0])))

    # --- stepping ------------------------------------------------------------------

    def step(self, q=None, qd=None) -> None:
        m, d = self.m, self.d
        if q is not None:
            self.q = np.asarray(q, float)
        d.qpos[self.arm_q] = self.q
        d.qvel[self.arm_v] = 0.0 if qd is None else qd
        mujoco.mj_step(m, d)
        d.qpos[self.arm_q] = self.q
        d.qvel[self.arm_v] = 0.0 if qd is None else qd
        tick = int(round(d.time / DT))
        self.peak_catch = max(self.peak_catch, -float(d.qpos[self.catch_adr]))
        if tick % 20 == 0:
            self.unwanted()
            if self.which == "jaws":
                self.peak_finger = max(self.peak_finger, *self.finger_moments().values())
                springs = [abs(d.joint(f"jaws_{a}").qpos[0]) * K_TOOL for a in "xz"]
                self.peak_spring = max(self.peak_spring, *springs)
        if tick % 100 == 0:
            self.log.append(
                {
                    "t": round(d.time, 2),
                    "state": self.state,
                    "door_deg": round(self.door_angle(), 2),
                    "module_tilt_deg": round(self.module_tilt(), 2),
                    "joints": self.q.round(4).tolist(),
                    "pins_up_mm": [round(v, 1) for v in self.pins_up()],
                }
            )
        if self.window is not None and tick % 16 == 0:
            if not self.window["viewer"].is_running():
                raise Stop
            self.window["viewer"].sync()
            self.window["clock"] += 16 * DT
            time.sleep(max(0.0, self.window["clock"] - time.time()))
            self.window["clock"] = max(self.window["clock"], time.time() - 0.2)

    def wait(self, seconds: float) -> None:
        for _ in range(int(seconds / DT)):
            self.step()

    def move(self, path, speed: float = SPEED, push=None, blend: float = BLEND) -> None:
        """Follow joint waypoints at `speed` (rad/s on the fastest joint), easing in and out.

        The joint trajectory is smoothed over `blend` seconds, twice, as a real controller rounds
        corners: without it the arm changes direction instantly and jolts whatever it holds.
        """
        path = [self.q] + [np.asarray(p, float) for p in path]
        lengths = [
            max(1e-6, float(np.abs(b - a).max())) for a, b in zip(path, path[1:], strict=False)
        ]
        stops = np.concatenate([[0], np.cumsum(lengths)])
        total = stops[-1]
        steps = max(2, int(total / speed / DT))
        at = np.linspace(0, total, steps)
        q = np.column_stack([np.interp(at, stops, [p[k] for p in path]) for k in range(6)])
        window = int(blend / DT)
        for _ in range(2):
            padded = np.vstack([np.repeat(q[:1], window, 0), q, np.repeat(q[-1:], window, 0)])
            summed = np.vstack([np.zeros(6), np.cumsum(padded, axis=0)])
            q = (summed[window:] - summed[:-window]) / window
        last = self.q.copy()
        for row in q:
            if push is not None:
                push()
            self.step(row, (row - last) / DT)
            last = row.copy()
        self.step(path[-1], np.zeros(6))

    def server_ok(self, name: str, path) -> None:
        hw = SimHardware()
        hw.q = [float(v) for v in self.q]
        try:
            r = hw.move_path([[float(v) for v in q] for q in path], speed=SPEED)
            if r["status"] != "arrived":
                self.server_refusals.append(f"{name}: {r}")
        except Exception as err:  # noqa: BLE001
            self.server_refusals.append(f"{name}: {err}")

    # --- planning ------------------------------------------------------------------

    def free(self, q, door=None, allow=(), module_free: bool = True) -> bool:
        """No arm / tool contact at joints q with the world as it is now."""
        m, p = self.m, self.plan
        p.qpos[:] = self.d.qpos
        p.qpos[self.arm_q] = q
        if door is not None:
            p.qpos[self.door_adr] = np.radians(door)
        mujoco.mj_kinematics(m, p)
        if door is not None and self.d.eq_active[m.equality("nut").id]:
            self.carry_module(p)  # still bolted on: it goes where the door goes
            mujoco.mj_kinematics(m, p)
        if self.carried is not None:  # the module rides with the flange and is an obstacle too
            tool = m.body("tool0").id
            rot = p.xmat[tool].reshape(3, 3)
            adr = m.joint("module_free").qposadr[0]
            p.qpos[adr : adr + 3] = p.xpos[tool] + rot @ self.carried[0]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (rot @ self.carried[1]).ravel())
            p.qpos[adr + 3 : adr + 7] = quat
            mujoco.mj_kinematics(m, p)
        mujoco.mj_collision(m, p)
        self.touched = []
        flange = p.xpos[m.body("tool0").id]
        if not (np.abs(flange[:2]).max() <= 1.39 and 0.06 <= flange[2] <= 1.59):
            self.touched = ["flange", "outside the server's box"]
            return False
        for con in p.contact:
            a, b = self.names[con.geom1], self.names[con.geom2]
            keep_off = self.clearance and any(x.startswith(self.keep_from) for x in (a, b))
            if con.dist > (self.clearance if keep_off else -0.001):
                continue
            ta, tb = m.geom_contype[con.geom1], m.geom_contype[con.geom2]
            pair = (a, b)
            if ROBOT not in (ta, tb) and not (self.carried is not None and MODULE in (ta, tb)):
                continue
            if self.carried is not None and any(x.startswith("env_module") for x in pair):
                if any(
                    x.startswith(("jaw", "env_module", "pin", "notch"))
                    for x in pair
                    if not x.startswith("env_module")
                ):
                    continue
            if any(x.startswith("catch") for x in pair):
                if all(x.startswith(("catch", "env_")) for x in pair):
                    continue
            if allow and any(x.startswith(allow) for x in pair):
                continue
            if not module_free and any(x.startswith("env_module") for x in pair):
                continue
            self.touched = [x or "arm" for x in pair]
            return False
        return True

    def solve(self, pos, rot, seed, offset: float = 0.0):
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rot, pos
        q = ik(matrix_to_posture(t), seed, [0, 0, offset, 0, 0, 0], iterations=100)
        if q is None:
            return None
        q = np.array(q)
        q += np.round((seed - q) / (2 * np.pi)) * 2 * np.pi
        return q if abs(q[5]) <= np.radians(c.CABLE_WRIST3) else None

    def cartesian(
        self,
        poses,
        offset: float,
        door=None,
        allow=(),
        seeds: int = 24,
        check_from: int = 0,
        carried_from: int | None = None,
    ):
        """Joint path through (position, rotation) poses with no jumps and no contact, or None."""
        rng = np.random.default_rng(3)
        for k in range(seeds):
            seed = (
                self.q
                if k == 0
                else rng.uniform(
                    [-np.pi, -np.pi, -2.6, -np.pi, -np.pi, -1.5], [np.pi, 0, 2.6, np.pi, np.pi, 1.5]
                )
            )
            qs = []
            for i, (pos, rot) in enumerate(poses):
                q = self.solve(pos, rot, seed, offset)
                if (
                    q is not None and i == 0 and k > 0
                ):  # a posture the arm can get to: shoulder above the table
                    q = (q + np.pi) % (2 * np.pi) - np.pi
                    if not -np.pi <= q[1] <= 0.1 or abs(q[5]) > np.radians(c.CABLE_WRIST3):
                        break
                if q is None or (i and np.abs(q - seed).max() > 0.5):
                    break
                angle = door(i) if callable(door) else door
                carried = carried_from is not None and i >= carried_from  # the module rides along
                if i >= check_from and not self.free(q, angle, allow, module_free=not carried):
                    self.blocked[f"pose {i}: {' on '.join(self.touched)}"] += 1
                    break
                qs.append(q)
                seed = q
            if len(qs) == len(poses):
                return qs
        return None

    def transfer(self, goal, door=None, iterations: int = 3000, seed: int = 0, allow=()):
        """A path keeping 10 mm off the module (none of it is meant to be touched on the way)."""
        self.clearance = 0.01
        self.m.geom_margin[self.module_geoms] = 0.01
        try:
            return self._transfer(goal, door, iterations, seed, allow)
        finally:
            self.clearance = 0.0
            self.m.geom_margin[self.module_geoms] = 0.0

    def _transfer(self, goal, door, iterations, seed, allow):
        """RRT-Connect in joint space from where the arm is to `goal`. Returns waypoints or None."""
        start = self.q.copy()
        goal = np.asarray(goal, float)

        def clear(a, b):
            n = max(1, int(np.abs(b - a).max() / 0.015))  # about 2 cm at full reach
            return all(self.free(a + (b - a) * i / n, door, allow) for i in range(1, n + 1))

        if clear(start, goal):
            return [goal]
        rng = np.random.default_rng(seed)
        trees = [[(start, None)], [(goal, None)]]

        def grow(tree, target, reach=0.35):
            i = min(range(len(tree)), key=lambda k: np.linalg.norm(tree[k][0] - target))
            a = tree[i][0]
            d = np.linalg.norm(target - a)
            b = target if d <= reach else a + (target - a) * reach / d
            if not clear(a, b):
                return None
            tree.append((b, i))
            return len(tree) - 1

        def walk(tree, i):
            out = []
            while i is not None:
                out.append(tree[i][0])
                i = tree[i][1]
            return out

        for k in range(iterations):
            a, b = (0, 1) if k % 2 == 0 else (1, 0)
            i = grow(trees[a], rng.uniform(-np.pi, np.pi, 6) * [1, 1, 1, 1, 1, 0.5])
            if i is None:
                continue
            x = trees[a][i][0]
            while True:
                j = grow(trees[b], x)
                if j is None:
                    break
                if np.linalg.norm(trees[b][j][0] - x) < 1e-9:
                    first, second = (i, j) if a == 0 else (j, i)
                    path = walk(trees[0], first)[::-1] + walk(trees[1], second)[1:]
                    for _ in range(120):  # shortcut
                        if len(path) < 3:
                            break
                        u, v = sorted(rng.choice(len(path), 2, replace=False))
                        if v - u > 1 and clear(path[u], path[v]):
                            path = path[: u + 1] + path[v:]
                    return path[1:]
        return None


# --------------------------------------------------------------------------------- stages


def tool_rotation(axis, roll):
    axis = unit(np.asarray(axis, float))
    ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    side = unit(np.cross(axis, ref))
    x = np.cos(roll) * side + np.sin(roll) * np.cross(axis, side)
    return np.column_stack([x, np.cross(axis, x), axis])


def need(path, what):
    if path is None:
        raise RuntimeError(f"no path: {what}")
    return path


def stage_door(sim: Sim) -> dict:
    cfg = sim.cfg
    sim.tool("stock")

    def handle(a):
        return door_world(cfg, c.DOOR_W + c.HANDLE_SIZE[1] / 2, c.LOCK_H, -c.HANDLE_DEPTH, a)

    angles = np.linspace(0, 94, 48)
    allow = ("env_handle", "env_edge", "env_cam")

    def pose_at(a, roll, k, yaw):
        a2 = a * k + 45 * (1 - k)  # how much the tool turns with the door
        axis = unit(door_world(cfg, 0, c.LOCK_H, 0, a2) - door_world(cfg, 1, c.LOCK_H, 0, a2))
        face = unit(door_world(cfg, 0.3, c.LOCK_H, -1, a2) - door_world(cfg, 0.3, c.LOCK_H, 0, a2))
        return handle(a), tool_rotation(axis * np.cos(yaw) - face * np.sin(yaw), roll)

    path = None
    for k, yaw in ((0.6, 0.0), (0.3, 0.0), (0.0, 0.0), (1.0, 1.0)):
        for roll in np.radians(range(0, 360, 45)):
            poses = [pose_at(a, roll, k, yaw) for a in angles]
            path = sim.cartesian(
                poses, c.FINGERTIP, door=lambda i: angles[i], allow=allow, seeds=10
            )
            if path is None:
                continue
            pos, rot = poses[0]
            back = [(pos - rot[:, 2] * d, rot) for d in np.linspace(0.10, 0.0, 6)]
            sim.q = path[0].copy()
            approach = sim.cartesian(back, c.FINGERTIP, door=0.0, allow=allow, seeds=1)
            sim.q = np.array(c.HOME, float)
            if approach is not None:
                break
            path = None
        if path is not None:
            break
    need(path, "follow the handle")
    sim.state = "door: approach"
    to_start = need(sim.transfer(approach[0], door=0.0), "home to handle")
    sim.server_ok("to handle", to_start + approach)
    sim.move(to_start)
    sim.move(approach, speed=0.15)
    sim.state = "door: opening"
    sim.server_ok("swing", path)
    sim.d.eq_active[sim.m.equality("hook").id] = 1
    sim.wait(0.3)
    sim.move(path, speed=0.2)
    sim.wait(0.5)
    opened = sim.door_angle()
    sim.state = "door: released"
    sim.d.eq_active[sim.m.equality("hook").id] = 0
    rot = flange_now(sim)[1]
    tip = sim.d.site("hook_tip").xpos.copy()
    away = sim.cartesian(
        [(tip - rot[:, 2] * d, rot) for d in np.linspace(0.0, 0.10, 6)],
        c.FINGERTIP,
        allow=allow,
        seeds=1,
    )
    if away is not None:
        sim.move(away, speed=0.15)
    sim.wait(4.0)
    held = sim.door_angle()
    sim.state = "door: back to home"
    home = need(sim.transfer(c.HOME), "away from the door")
    sim.move(home)
    return {
        "ok": bool(opened > 90 and 86 < held < 95 and sim.peak_catch > 0.012),
        "opened_to_deg": round(opened, 1),
        "rests_on_catch_deg": round(held, 1),
        "catch_pushed_down_mm": round(sim.peak_catch * 1000, 1),
    }


def stage_nut(sim: Sim) -> dict:
    cfg = sim.cfg
    sim.tool("socket")
    door = sim.door_angle()
    tip = door_world(cfg, c.STUD_FROM_HINGE, c.STUD_H, c.STUD_TIP, door)
    into = unit(door_world(cfg, c.STUD_FROM_HINGE, c.STUD_H, 0, door) - tip)
    path = None
    allow = ("env_nut", "env_stud")
    for roll in np.radians(range(0, 360, 30)):
        rot = tool_rotation(into, roll)
        poses = [(tip - into * d, rot) for d in np.linspace(0.12, 0.002, 10)]
        path = sim.cartesian(poses, c.SOCKET_TIP, allow=allow, seeds=8)
        if path is not None and abs(path[-1][5]) < np.radians(60):
            break
    need(path, "socket to the nut")
    sim.state = "nut: approach"
    to_start = need(sim.transfer(path[0]), "home to nut")
    sim.server_ok("to nut", to_start + path)
    sim.move(to_start)
    sim.move(path, speed=0.12)
    sim.state = "nut: unscrewing"
    push = 20.0
    point = door_world(cfg, c.STUD_FROM_HINGE, c.STUD_H, c.STUD_TIP, door)

    def apply():
        sim.d.xfrc_applied[:] = 0
        body = sim.m.body("door").id
        force = into * push
        sim.d.xfrc_applied[body, :3] = force
        sim.d.xfrc_applied[body, 3:] = np.cross(point - sim.d.xipos[body], force)

    before = sim.door_angle()
    q = sim.q.copy()
    moved = 0.0
    for turn in (1.2, -1.2, 1.2, -1.2):
        target = q.copy()
        target[5] = q[5] + turn
        sim.move([target], speed=0.8, push=apply)
        moved = max(moved, abs(sim.door_angle() - before))
    sim.move([q], speed=0.8, push=apply)
    sim.d.xfrc_applied[:] = 0
    sim.wait(1.0)
    sim.state = "nut: back off"
    sim.move(path[::-1], speed=0.12)
    sim.move([q for q in to_start[::-1][1:]] + [np.array(c.HOME)])
    return {
        "ok": moved < 1.0,
        "socket_push_N": push,
        "door_moved_deg": round(moved, 2),
        "door_after_deg": round(sim.door_angle(), 1),
    }


def stage_swing(sim: Sim) -> dict:
    sim.wait(1.0)
    before = sim.module_tilt()
    bottom0 = sim.module_point(MID, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM)
    sim.state = "nut off: gravity"
    sim.d.eq_active[sim.m.equality("nut").id] = 0
    times, tilts = [], []
    for i in range(int(6.0 / DT)):
        sim.step()
        if i % 10 == 0:
            times.append(i * DT)
            tilts.append(sim.module_tilt())
    a = np.array(tilts)
    mid = (a.max() + a.min()) / 2 if len(a) else 0.0
    ups = [times[i] for i in range(1, len(a)) if a[i - 1] < mid <= a[i]]
    period = float(np.diff(ups).mean()) if len(ups) > 2 else float("nan")
    adr = sim.m.joint("module_free").dofadr[0]
    sim.state = "waiting for it to settle"
    sim.m.dof_damping[adr + 3 : adr + 6] = 1.0  # the robot would wait; this only shortens it
    sim.wait(6.0)
    sim.m.dof_damping[adr + 3 : adr + 6] = 0.0
    sim.wait(0.5)
    after = sim.module_tilt()
    gap = (
        float(
            (sim.module_point(MID, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM) - bottom0) @ sim.outward()
        )
        * 1000
    )
    return {
        "ok": abs(abs(before) - 4) < 0.6 and abs(after) < 0.6 and 25 < gap < 55,
        "tilt_fastened_deg": round(before, 2),
        "tilt_free_deg": round(after, 2),
        "bottom_moved_out_mm": round(gap, 1),
        "swing_period_s": round(period, 2),
    }


def removal_poses(sim: Sim):
    """Flange poses for the jaws, from where the module is now (what a camera would give)."""
    out = sim.outward()
    up = np.array([0, 0, 1.0])
    across = unit(np.cross(up, out))
    near, far = mp.profile(JAW_UP)
    middle = (near + far) / 2
    ledge = sim.module_point(middle + 0.0, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM) - up * 0.0008
    pins = np.mean([sim.d.geom(f"pin{i}").xpos for i in range(2)], axis=0)

    def rot_for(tilt):  # tool axis leaning `tilt` deg, + = its bottom out (like the module)
        a = np.radians(tilt)
        axis = up * np.cos(a) - out * np.sin(a)
        x = unit(out - axis * (out @ axis)) * FLIP
        return np.column_stack([x, np.cross(axis, x), axis])

    def flange(ledge_point, tilt):
        r = rot_for(tilt)
        return ledge_point + r[:, 0] * FLIP * CRANK - r[:, 2] * LEDGE, r

    start_tilt = sim.module_tilt()
    beyond = start_tilt + BEYOND

    def swung(angle):  # the ledge point if the module turns about its pins to `angle`
        a = np.radians(angle - start_tilt)
        v = ledge - pins
        axis_out, axis_up = v @ out, v @ up
        along = v @ across
        return (
            pins
            + across * along
            + out * (axis_out * np.cos(a) - axis_up * np.sin(a))
            + up * (axis_up * np.cos(a) + axis_out * np.sin(a))
        )

    # the door leans with the cabinet: lift along the plate and draw out along the tube, not level
    frame = sim.d.body("door").xmat.reshape(3, 3)
    plate_up, tube = frame[:, 2].copy(), frame[:, 0].copy()
    legs = {
        "approach": [flange(ledge - up * d, start_tilt) for d in np.linspace(0.085, 0.0, 14)],
        "pull": [flange(swung(a), a) for a in np.linspace(start_tilt, beyond, 5)],
        "push up": [flange(swung(beyond) + plate_up * h, beyond) for h in np.linspace(0, LIFT, 6)],
        "upright": [
            flange(swung(beyond) + plate_up * LIFT, a) for a in np.linspace(beyond, CARRY_TILT, 6)
        ],
        "draw out": [
            flange(swung(beyond) + plate_up * LIFT + tube * d, CARRY_TILT)
            for d in np.linspace(0, 0.14, 12)
        ],
    }
    return legs, swung(beyond)


def stage_jaws(sim: Sim) -> dict:
    sim.tool("jaws")
    legs, _ = removal_poses(sim)
    flat = [p for leg in legs.values() for p in leg]
    sim.blocked.clear()
    path = sim.cartesian(
        flat, 0.0, allow=("jawF", "jawB"), seeds=60, carried_from=len(legs["approach"])
    )
    need(path, f"jaws under the module and out; blocked by {sim.blocked.most_common(4)}")
    sim.paths = {}
    i = 0
    for name, leg in legs.items():
        sim.paths[name] = path[i : i + len(leg)]
        i += len(leg)
    sim.state = "jaws: to below the module"
    to_start = need(sim.transfer(sim.paths["approach"][0]), "home to under the module")
    sim.server_ok("to under", to_start + path)
    sim.move(to_start)
    sim.state = "jaws: up from below"
    sim.move(sim.paths["approach"], speed=0.08)
    sim.wait(0.5)
    return {
        "ok": abs(sim.module_tilt()) < 2.0 and sim.peak_finger < 5.0,
        "module_tilt_deg": round(sim.module_tilt(), 2),
        "peak_finger_Nm": round(sim.peak_finger, 2),
    }


def stage_remove(sim: Sim) -> dict:
    out = {}
    for name, speed in (("pull", 0.05), ("push up", 0.04), ("upright", 0.05), ("draw out", 0.08)):
        sim.state = f"remove: {name}"
        sim.move(sim.paths[name], speed=speed)
        sim.wait(0.5)
        if name == "push up" and GRIP_N:  # close only now: closing earlier lifts one pin first
            for force in np.linspace(2, GRIP_N, 10):
                sim.grip(force)
                sim.wait(0.1)
            sim.wait(0.5)
        if name == "push up":
            pins = sim.pins_up()
            out["pins_up_mm"] = [round(v, 1) for v in pins]
            out["module_roll_deg"] = round(sim.module_roll(), 1)
            if min(pins) < NOTCH * 1000:
                out.update(
                    ok=False,
                    why="a pin is still in its notch: do not pull out",
                    peak_finger_Nm=round(sim.peak_finger, 2),
                )
                return out
    near = np.vstack(mp.parts()) + [BACK, 0, 0]
    r_hole = np.hypot(near[:, 1] + c.TUBE_FROM_HINGE, near[:, 2] - c.DOOR_Z - c.TUBE_H)
    near = near[r_hole < 0.125][::20]
    world = near @ sim.d.xmat[sim.module].reshape(3, 3).T + sim.d.xpos[sim.module]
    door = sim.d.body("door")
    depth = (world - door.xpos) @ door.xmat.reshape(3, 3)[:, 0]
    clear = float(depth.min() - c.TUBE_LENGTH) * 1000
    slip = sim.on_fingers()
    out["module_roll_end_deg"] = round(sim.module_roll(), 1)
    out.update(
        ok=bool(
            clear > 0
            and np.abs(slip[[0, 2]]).max() < 20
            and abs(slip[1]) < JAW_HALF * 1000
            and abs(sim.module_tilt()) < 10
            and abs(sim.module_roll()) < 5
            and sim.peak_finger < 5.0
        ),
        clear_of_tube_mm=round(clear),
        module_tilt_deg=round(sim.module_tilt(), 1),
        slip_front_side_up_mm=[round(float(v)) for v in slip],
        peak_finger_Nm=round(sim.peak_finger, 2),
        peak_finger_spring_N=round(sim.peak_spring, 1),
        door_deg=round(sim.door_angle(), 1),
    )
    return out


def place_pose(sim: Sim, place_xy, heading, top):
    """Flange pose that holds the module upright with its bottom at `top` over place_xy."""
    out0 = sim.outward()
    cos, sin = np.cos(heading), np.sin(heading)
    out = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.0]]) @ out0
    up = np.array([0, 0, 1.0])
    rot = np.column_stack([out * FLIP, np.cross(up, out * FLIP), up])
    bottom = np.array([*place_xy, top])
    return bottom + out * CRANK - up * LEDGE, rot, out, bottom


class Carrier(carry_plan.Cell):
    """scripts/carry.py's planner (position and heading only, tool vertical) on this simulation."""

    def __init__(self, sim: Sim):
        self.sim = sim
        flange_pos, flange_rot = flange_now(sim)
        self.start = np.array([*flange_pos, 0.0])
        # keep the finger angle the removal ended with: it holds the module plumb. Only position and
        # heading change. Levelling the tool here would tip the module.
        self.level_rot = self.grasp_rot = flange_rot
        module_rot = sim.d.xmat[sim.module].reshape(3, 3)
        sim.carried = (
            flange_rot.T @ (sim.d.xpos[sim.module] - flange_pos),
            flange_rot.T @ module_rot,
        )

    def hits(self, q) -> set[str]:
        return set() if self.sim.free(q) else {" on ".join(self.sim.touched)}


def stage_carry(sim: Sim) -> dict:
    sim.state = "carry"
    cell = Carrier(sim)
    stand = [i for i, name in enumerate(sim.names) if name.startswith(("env_stand", "env_rail"))]
    sim.m.geom_margin[stand] = 0.025  # the smoothed motion cuts corners: stay well off the stand
    sim.clearance, sim.keep_from = 0.025, ("env_stand", "env_rail")
    out, bottom = sim.goal[2], sim.goal[3]
    heading = np.arctan2(out[1], out[0]) - np.arctan2(*sim.outward()[1::-1])
    heading = float((heading + np.pi) % (2 * np.pi) - np.pi)
    # where the flange must be for the module's bottom to land on the stand, turned by `heading`
    near, far = mp.profile(JAW_UP)
    held = sim.module_point((near + far) / 2, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM) - cell.start[:3]
    turn = cell.rotation(heading) @ cell.level_rot.T
    down_at = bottom - turn @ held
    sim.goal = (down_at, cell.rotation(heading), out, bottom)
    above = np.array([*(down_at + [0, 0, 0.08]), heading])
    try:
        # straight back from the door first, then plan the rest
        away = cell.start + [*(sim.outward() * 0.12), 0]
        out_qs = need(cell.straight(cell.start, sim.q, away), "step back from the door")
        path = None
        for seed in range(4):
            path = carry_plan.plan(cell, away, out_qs[-1], above, seed=seed, iterations=700)
            if path is not None:
                break
        need(path, "carry to the stand")
        path = carry_plan.shortcut(cell, path)
        joints = [*out_qs, *need(carry_plan.dense(cell, path), "carry, in full")[1:]]
    finally:
        sim.carried = None
        sim.clearance, sim.keep_from = 0.0, ("env_module",)
        sim.m.geom_margin[stand] = 0.0
    sim.server_ok("carry", joints)
    sim.move(joints, speed=CARRY_SPEED, blend=0.8)
    sim.wait(1.0)
    tilt = sim.module_tilt_total()
    near, far = mp.profile(JAW_UP)
    return {
        "ok": bool(tilt < 10 and sim.peak_finger < 5.0),
        "waypoints": len(joints),
        "module_off_vertical_deg": round(tilt, 1),
        "peak_finger_Nm": round(sim.peak_finger, 2),
    }


def stage_place(sim: Sim) -> dict:
    sim.state = "place"
    pos, rot, out, bottom = sim.goal
    up = np.array([0, 0, 1.0])
    down = need(
        sim.cartesian(
            [(pos + up * d, rot) for d in np.linspace(0.10, 0.0, 10)],
            0.0,
            allow=("jawF", "jawB", "env_stand", "env_rail"),
            seeds=1,
        ),
        "lower onto the stand",
    )
    sim.move(down, speed=0.05)
    sim.wait(0.5)
    slide = need(
        sim.cartesian(
            [(pos - up * d, rot) for d in np.linspace(0.0, 0.09, 10)],
            0.0,
            allow=("jawF", "jawB", "env_stand", "env_rail"),
            seeds=1,
        ),
        "drop the fingers away",
    )
    sim.move(slide, speed=0.05)
    sim.state = "place: done"
    sim.wait(3.0)
    tilt = sim.module_tilt_total()
    p = sim.module_point(MID, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM)
    off = float(np.linalg.norm(p - bottom))
    return {
        "ok": tilt < 15 and off < 0.08,
        "module_off_vertical_deg": round(tilt, 1),
        "from_intended_spot_mm": round(off * 1000),
    }


def flange_now(sim: Sim):
    t = np.eye(4)
    from team_solution.geometry import fk_matrix

    t = fk_matrix(sim.q)
    return t[:3, 3].copy(), t[:3, :3].copy()


def module_tilt_total(sim: Sim) -> float:
    up = sim.d.xmat[sim.module].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))


Sim.module_tilt_total = module_tilt_total


def module_roll(sim: Sim) -> float:
    """Lean of the module sideways, in the plane of the door (deg)."""
    up = sim.d.xmat[sim.module].reshape(3, 3)[:, 2]
    across = unit(np.cross([0, 0, 1.0], sim.outward()))
    return float(np.degrees(np.arctan2(up @ across, up[2])))


Sim.module_roll = module_roll

PLACE = ((-0.9, -0.5), 0.0, 0.35)  # stand: x, y, heading, top (from scripts/carry.py)


def run(mount: bool = False, until: str = "place", view: bool = False, quiet: bool = False) -> dict:
    path, cfg, _ = build(mount)
    probe = Sim(path, cfg, mount)
    probe.d.qpos[probe.door_adr] = np.radians(90)
    mujoco.mj_forward(probe.m, probe.d)
    goal = place_pose(probe, PLACE[0], PLACE[1], PLACE[2])
    add_stand(path, {"out": goal[2], "across": np.cross([0, 0, 1.0], goal[2]), "bottom": goal[3]})
    sim = Sim(path, cfg, mount)
    sim.goal = goal
    stages = {
        "door": stage_door,
        "nut": stage_nut,
        "swing": stage_swing,
        "jaws": stage_jaws,
        "remove": stage_remove,
        "carry": stage_carry,
        "place": stage_place,
    }
    results: dict = {}

    def go() -> None:
        for name in STAGES:
            try:
                results[name] = stages[name](sim)
            except RuntimeError as err:
                results[name] = {"ok": False, "why": str(err)}
            if not quiet:
                r = dict(results[name])
                print(f"{'PASS' if r.pop('ok') else 'FAIL'}  {name:7s} {r}", flush=True)
            if not results[name]["ok"] or name == until:
                return

    try:
        if view:
            from mujoco import viewer as mj_viewer

            with mj_viewer.launch_passive(
                sim.m, sim.d, show_left_ui=False, show_right_ui=False
            ) as v:
                v.cam.lookat[:] = [-0.1, -0.75, 0.3]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.4, 35, -18
                sim.window = {"viewer": v, "clock": time.time()}
                go()
                while v.is_running():
                    sim.step()
        else:
            go()
    except Stop:
        pass
    results["unwanted_contacts_N"] = {k: round(v, 1) for k, v in sorted(sim.hits.items())}
    results["server_would_refuse"] = sim.server_refusals
    Path("data/cell_sim_log.json").write_text(
        json.dumps({"mount": mount, "results": results, "log": sim.log})
    )
    return results


def play(mount: bool = False) -> None:
    """Hands on, no robot motion: drag the door, module or catch and see what the physics does.

    Double-click a body, then Ctrl + right-drag to pull it.  N: nut on/off.  O: door open on the
    catch / shut.  R: start again.  The arm stays parked.
    """
    from mujoco import viewer as mj_viewer

    path, cfg, _ = build(mount)
    sim = Sim(path, cfg, mount)
    m, d = sim.m, sim.d
    nut = m.equality("nut").id
    keys: list[str] = []

    def put(door_deg: float) -> None:
        sim.reset()
        d.qpos[sim.door_adr] = np.radians(door_deg)
        mujoco.mj_forward(m, d)
        sim.carry_module(d)
        mujoco.mj_forward(m, d)

    put(90.1)
    door = 90.1
    print(play.__doc__)
    with mj_viewer.launch_passive(
        m, d, key_callback=lambda k: keys.append(chr(k)), show_left_ui=False
    ) as v:
        v.cam.lookat[:] = [0.0, -1.0, 0.45]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.2, 62, -8
        clock, said = time.time(), 0.0
        while v.is_running():
            while keys:
                key = keys.pop(0)
                if key == "N":
                    d.eq_active[nut] = not d.eq_active[nut]
                    print("nut", "on" if d.eq_active[nut] else "OFF")
                elif key in "OR":
                    door = (0.0 if door else 90.1) if key == "O" else door
                    put(door)
            with v.lock():
                for _ in range(16):
                    d.xfrc_applied[:] = 0
                    mujoco.mjv_applyPerturbForce(m, d, v.perturb)
                    d.qpos[sim.arm_q] = sim.q
                    d.qvel[sim.arm_v] = 0
                    mujoco.mj_step(m, d)
            v.sync()
            if d.time - said > 1.0 or d.time < said:
                said = d.time
                pins = sim.pins_up()
                print(
                    f"door {sim.door_angle():5.1f} deg   module {sim.module_tilt():+5.1f} deg from plumb   pins {pins[0]:4.0f} {pins[1]:4.0f} mm",
                    end="\r",
                )
            clock += 16 * DT
            time.sleep(max(0.0, clock - time.time()))
            clock = max(clock, time.time() - 0.2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--mount", action="store_true")
    parser.add_argument("--until", default="place", choices=STAGES)
    parser.add_argument("--play", action="store_true", help="hands-on window, no robot motion")
    args = parser.parse_args()
    if args.play:
        play(args.mount)
        return
    started = time.time()
    results = run(args.mount, args.until, args.view)
    print("unwanted contacts (peak N):", results["unwanted_contacts_N"] or "none")
    print("server would refuse:", results["server_would_refuse"] or "nothing")
    print(f"({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
