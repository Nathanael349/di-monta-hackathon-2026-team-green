"""
MuJoCo model of the cell, built from measurements. Desk only.

    python -m team_solution.cell_model                 window, door and joints on sliders
    python -m team_solution.cell_model --physics       the same with gravity and the door closing
    python -m team_solution.cell_model --check         reach of nut and handle, no window
    python -m team_solution.cell_model --shot out.png  a picture, no window
    python -m team_solution.cell_model --xml           write data/ur20_mujoco/cell.xml

World frame = the controller's Base frame (m). Needs `make mujoco-model`, the `sim` extra and
data/docs/model.stl. If data/cell_fit.json exists (team_solution.cell_fit), the machine's
position comes from the robot instead of from the tape measure.

Every number below says where it comes from. GUESS values are the ones to measure.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from team_solution.geometry import ik, matrix_to_posture

ROOT = Path(__file__).resolve().parents[1]
ARM_XML = ROOT / "data/ur20_mujoco/ur20.xml"
SCAN = ROOT / "data/docs/model.stl"
FIT = ROOT / "data/cell_fit.json"

# TAPE = team's tape measure · PHOTO = rectified from the straight-on door photo (agrees with
# TAPE on the stud within 1 cm) · SHEET = manufacturer's datasheet · GUESS = measure it

# --- room and table
TABLE_W, TABLE_D, TABLE_H = 0.96, 0.51, 0.68  # TAPE, PDF p.5 (x, y, z)
BASE_TO_EDGE = 0.125  # PHOTO p.6: base axis -> table edge facing the machine
BASE_PLATE = 0.015  # GUESS: robot's mounting plate on the table
FLOOR = -(TABLE_H + BASE_PLATE)
TABLE_TO_PANEL = 1.16  # TAPE, p.6 (p.6 also: 63 cm left when the door is open 90 deg)

# --- door: heights above the door's bottom edge, `from hinge` across it
DOOR_W, DOOR_H, DOOR_Z = 0.605, 1.68, 0.235  # TAPE: width, height, bottom above floor
SHELL_TOP, SHELL_LOCK = 0.065, 0.115  # TAPE: depth in front of the inner plate
LOCK_H = 1.01  # TAPE, p.3: 8 cm handle starting 97 cm up
HANDLE_DEPTH = 0.048  # PHOTO p.3: handle centre in front of the inner plate
HANDLE_SIZE = (0.025, 0.03, 0.08)  # width TAPE/user, reach GUESS, height TAPE
STUD_FROM_HINGE, STUD_H = 0.155, 1.08  # TAPE (PHOTO says 0.154, 1.073)
STUD_TIP, NUT_SEAT = 0.060, 0.052  # TAPE: from the inner plate
STUD_CLEAR = 0.018  # GUESS: the scan covers the stud; it is cut back to the seat this far round
# hinge on +x (the left, seen from the robot): PHOTO, the room and front views show the lock
NUT_FLATS, NUT_HEIGHT = 0.010, 0.005  # GUESS: standard M6 hex nut
TUBE_FROM_HINGE, TUBE_H = 0.250, 1.26  # the module's centre line (its hole sits on it); PHOTO
TUBE_R = 0.0755  # PHOTO
TUBE_LENGTH = 0.10  # PHOTO p.3 side view, +-2 cm. Matters for taking the module off
BRACKET = (0.055, 0.432, 1.571, 1.626)  # PHOTO: top holder (from hinge a..b, height a..b)
BRACKET_DEPTH = 0.008  # GUESS
LEDGES = ((0.882, 0.949), (0.620, 0.660))  # PHOTO: cross bars below the module
LEDGE_DEPTH = 0.035  # GUESS
CABINET_DEPTH = 0.60  # GUESS

# --- module: the scan gives the shape, stretched to the taped size (it is 8.4 cm thick)
MODULE_SIZE = (0.437, 0.595, 0.065)  # TAPE, p.1: width, height, thickness
MODULE_FROM_HINGE = 0.250  # TAPE, p.4: 13.6 cm from the lock edge, 43.7 wide
MODULE_BOTTOM = 1.03  # TAPE, p.4
MODULE_MASS = 5.0  # TAPE

# --- tool, along the flange's z axis. Fingers open along flange x (GUESS: which axis)
ADAPTER = 0.010  # GUESS: camera bracket ring between flange and quick changer
QUICK_CHANGER = 0.0136  # SHEET
BODY, PLATFORM = 0.145, 0.099  # SHEET: gripper mount face -> fingertip, -> finger platform
FINGERTIP = ADAPTER + QUICK_CHANGER + BODY  # flange -> fingertip
FINGER = (0.009, 0.032)  # SHEET: thickness, width
GRIP_MIN, GRIP_MAX = 0.033, 0.071  # the cell's server
GRIPPER_MASS = 1.1 + 0.06  # SHEET
CAMERA_SIZE = (0.029, 0.124, 0.026)  # SHEET (x, y, z)
CAMERA_OFFSET = 0.078  # GUESS: from the tool axis; the hand-eye result replaces it
CAMERA_Z = ADAPTER + 0.025  # GUESS
CAMERA_FOVY = 58.0  # GUESS until a recorded frame gives the intrinsics
SOCKET_TIP = 0.25  # GUESS: flange -> end of the socket tool, which does not exist yet
SOCKET_R = 0.008  # GUESS

# --- dynamics (only for --physics)
DOOR_MASS = 25.0  # GUESS
CLOSING_N = 10.0  # GUESS: force besides gravity, at the free edge; makes it shut from 90 deg
UR_EFFORT = (738, 738, 433, 107, 107, 107)  # SHEET (ur_description), N m
KP = (8000, 8000, 5000, 1500, 1500, 1000)  # simulation servo, not UR's controller
CABLE_WRIST3 = 180.0  # GUESS: wrist 3 range the camera cable allows, deg
HOME = (0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]

DEFAULTS = {
    # hinge axis (on the inner plate) in the base frame
    "hinge_x": 0.17,  # PHOTO p.6, +-4 cm: machine centre 13 cm to -x of the base
    "hinge_y": -(BASE_TO_EDGE + TABLE_TO_PANEL + SHELL_TOP),
    "dz": 0.0,
    "machine_yaw": 0.0,  # GUESS, deg
    # TAPE, p.5 phone level: 4 deg. Direction GUESS: top away from the robot is the worst case
    # for reach. cell_fit measures both directions
    "tilt_back_deg": 4.0,
    "tilt_side_deg": 0.0,  # GUESS: top towards the lock edge
    "door_open": 90.0,
}


def settings() -> dict:
    return dict(DEFAULTS, **(json.loads(FIT.read_text()) if FIT.exists() else {}))


def to_world(p, cfg: dict, heading: float) -> np.ndarray:
    """
    A door-frame point in the base frame: `heading` (rad) turns it about the hinge, then the
    machine leans (back, and towards the lock edge) about the door's bottom, where the tape was.
    """
    cos, sin = np.cos(heading), np.sin(heading)
    q = np.array([cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2] - DOOR_Z])
    b = np.radians(cfg["tilt_back_deg"])
    lean = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    g = np.radians(-cfg["tilt_side_deg"])  # the lock edge is at -x
    side = np.array([[np.cos(g), 0, np.sin(g)], [0, 1, 0], [-np.sin(g), 0, np.cos(g)]])
    return np.array([cfg["hinge_x"], cfg["hinge_y"], FLOOR + cfg["dz"] + DOOR_Z]) + side @ lean @ q


def door_point(from_hinge: float, height: float, depth: float = 0.0) -> list[float]:
    """Door frame: x out of the inner plate, y towards the hinge, z up from the floor."""
    return [depth, -from_hinge, DOOR_Z + height]


def scan_parts(path: Path = SCAN, cell: float = 0.035) -> list[np.ndarray]:
    """
    The module scan as small convex pieces (point sets), in the door frame. MuJoCo collides a
    mesh as its convex hull, which would fill the ring's hole; pieces keep it open.
    """
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    tri = np.frombuffer(
        raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n
    )
    v = tri["v"].astype(float)
    lo = v.reshape(-1, 3).min(0)
    v = (v - lo) * (np.array(MODULE_SIZE) / (v.reshape(-1, 3).max(0) - lo))
    v[..., 0] -= MODULE_SIZE[0] / 2
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(n, 150_000, p=area / area.sum())
    a, b = rng.random((2, len(pick), 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    t = v[pick]
    s = t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])
    # scan: x towards the free edge, y down from the top, z out of the door (back at z min)
    top = MODULE_BOTTOM + s[:, 1].max()
    p = np.column_stack(
        [s[:, 2] - s[:, 2].min(), -(MODULE_FROM_HINGE + s[:, 0]), DOOR_Z + top - s[:, 1]]
    )
    # the nut sits on a tab: nothing of the module is in front of the seat around the stud
    stud = door_point(STUD_FROM_HINGE, STUD_H)
    near = np.hypot(p[:, 1] - stud[1], p[:, 2] - stud[2]) < STUD_CLEAR
    p[near, 0] = np.minimum(p[near, 0], NUT_SEAT)
    # also split by quadrant around the stud, so no piece's hull closes over the nut
    quadrant = np.floor(np.arctan2(p[:, 2] - stud[2], p[:, 1] - stud[1]) / (np.pi / 2))
    keys = np.column_stack([np.floor(p[:, 1:] / cell), near, quadrant]).astype(int)
    _, label = np.unique(keys, axis=0, return_inverse=True)
    parts = []
    for i in range(label.max() + 1):
        q = p[label.ravel() == i]
        if len(q) < 20 or np.linalg.svd(q - q.mean(0), compute_uv=False)[-1] < 0.004:
            continue  # slivers: qhull cannot make a solid of them
        parts.append(q)
    return parts


def hexagon(flats: float, x0: float, x1: float) -> list[float]:
    r = flats / np.sqrt(3)
    return [
        v
        for x in (x0, x1)
        for a in np.radians(range(0, 360, 60))
        for v in (x, r * np.cos(a), r * np.sin(a))
    ]


def build(cfg: dict | None = None, xml: Path | None = None):
    """The compiled model and its data, posed at `cfg` (see DEFAULTS) with the arm at home."""
    import mujoco

    cfg = dict(settings(), **(cfg or {}))
    if not ARM_XML.exists():
        raise FileNotFoundError("no UR20 model: run `make mujoco-model`")
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    box, cyl, mesh = (
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_MESH,
    )
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1400, 1000
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.body("base_link").quat = [0, 0, 0, 1]  # makes the world the controller's Base frame
    for body in spec.bodies:
        for geom in body.geoms:  # the arm
            geom.contype, geom.conaffinity = 1, 3
            geom.rgba = [0.75, 0.77, 0.8, 1]
        if body.name != "world":
            body.gravcomp = 1  # the UR controller compensates gravity

    def add(body, name, kind, size, pos, rgba, robot=False, solid=True, **more):
        g = body.add_geom(name=name, type=kind, pos=pos, rgba=rgba, **more)
        if size is not None:
            g.size = list(size) + [0] * (3 - len(size))
        g.contype = 0 if not solid else (1 if robot else 2)
        g.conaffinity = 0 if not solid else (3 if robot else 1)
        if not solid:
            g.mass = 0
        return g

    def slab(body, name, lo, hi, rgba, **more):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return add(body, name, box, (hi - lo) / 2, (hi + lo) / 2, rgba, **more)

    world = spec.worldbody
    world.add_light(pos=[0, 0.5, 2.5], dir=[0.1, -0.5, -1])
    grey, steel = [0.55, 0.55, 0.55, 1], [0.7, 0.72, 0.75, 1]
    black, shell = [0.08, 0.08, 0.09, 1], [0.15, 0.16, 0.19, 1]
    slab(world, "env_floor", (-2.5, -3, FLOOR - 0.02), (2.5, 1.5, FLOOR), grey)
    front, back, top = -BASE_TO_EDGE, TABLE_D - BASE_TO_EDGE, -BASE_PLATE
    half = TABLE_W / 2  # PHOTO: the base sits in the middle of the long side
    slab(world, "env_table", (-half, front, top - 0.045), (half, back, top), steel)
    for i, (x, y) in enumerate(
        [(x, y) for x in (-half, half - 0.045) for y in (front, back - 0.045)]
    ):
        slab(world, f"env_leg{i}", (x, y, FLOOR), (x + 0.045, y + 0.045, top - 0.045), steel)
    add(
        world,
        "env_plate",
        box,
        (0.1, 0.1, BASE_PLATE / 2),
        (0, 0, -BASE_PLATE / 2),
        steel,
        solid=False,
    )  # the base mesh stands on it
    for i, (lo, hi) in enumerate(
        [
            ((1.395, -1.4), (1.4, 1.4)),
            ((-1.4, -1.4), (-1.395, 1.4)),
            ((-1.4, 1.395), (1.4, 1.4)),
            ((-1.4, -1.4), (1.4, -1.395)),
        ]
    ):  # the server's workspace box, drawn at its floor
        slab(world, f"limit{i}", (*lo, 0.048), (*hi, 0.052), [1, 0.8, 0, 1], solid=False)

    # machine frame: the door frame of the closed door
    yaw = np.radians(cfg["machine_yaw"] - 90)
    quat, turn, lean = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([0, 0, 1.0]), yaw)
    mujoco.mju_axisAngle2Quat(lean, np.array([1.0, 0, 0]), np.radians(cfg["tilt_back_deg"]))
    side, tilted = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(side, np.array([0, 1.0, 0]), np.radians(-cfg["tilt_side_deg"]))
    mujoco.mju_mulQuat(tilted, side, lean)
    mujoco.mju_mulQuat(quat, tilted, turn)
    machine = world.add_body(name="machine", pos=to_world([0, 0, 0], cfg, yaw), quat=quat)
    roof = DOOR_Z + DOOR_H
    wall = [0.35, 0.36, 0.4, 0.45]
    for name, lo, hi in (
        ("side_hinge", (0.0, 0.0, 0.1), (CABINET_DEPTH, 0.02, roof)),
        ("side_lock", (0.0, -DOOR_W - 0.02, 0.1), (CABINET_DEPTH, -DOOR_W, roof)),
        ("back", (CABINET_DEPTH, -DOOR_W - 0.02, 0.1), (CABINET_DEPTH + 0.02, 0.02, roof)),
        ("roof", (0.02, -DOOR_W, roof), (CABINET_DEPTH, 0.0, roof + 0.02)),
    ):
        slab(machine, f"env_{name}", lo, hi, wall)

    door = machine.add_body(name="door")
    door.add_joint(
        name="door_open",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, -1],
        range=[0, 120] if spec.compiler.degree else np.radians([0, 120]),
        damping=2.0,
        limited=True,
    )

    def part(name, h0, h1, w0, w1, d0, d1, rgba, **more):
        """A box on the door: height, from-hinge and depth ranges."""
        slab(
            door,
            name,
            (d0, -w1, DOOR_Z + h0),
            (d1, -w0, DOOR_Z + h1),
            rgba,
            **more,
        )

    # inner plate (with the real opening low down) and the front shell
    m = DOOR_MASS
    part("env_plate_upper", 0.62, DOOR_H, 0, DOOR_W, -0.012, 0, black, mass=m * 0.5)
    part("env_plate_bottom", 0, 0.10, 0, DOOR_W, -0.012, 0, black, mass=m * 0.05)
    part("env_plate_hinge", 0.10, 0.62, 0, 0.07, -0.012, 0, black, mass=m * 0.05)
    part("env_plate_lock", 0.10, 0.62, 0.506, DOOR_W, -0.012, 0, black, mass=m * 0.05)
    part("env_front", 0.62, DOOR_H, 0, DOOR_W, -SHELL_TOP, -SHELL_TOP + 0.01, shell, mass=m * 0.35)
    for name, h0, h1, depth in (
        ("low", 0.0, 0.6, SHELL_TOP + 0.02),
        ("mid", 0.6, 1.35, SHELL_LOCK),
        ("top", 1.35, DOOR_H, SHELL_TOP),
    ):  # the curved side wall at the lock edge, in three steps (GUESS: where it curves)
        part(f"env_edge_{name}", h0, h1, DOOR_W - 0.015, DOOR_W, -depth, 0, shell, mass=0.01)
    for i, (h0, h1) in enumerate(LEDGES):
        part(f"env_ledge{i}", h0, h1, 0.022, 0.575, 0, LEDGE_DEPTH, shell, mass=0.01)
    w0, w1, h0, h1 = BRACKET
    part("env_bracket", h0, h1, w0, w1, 0, BRACKET_DEPTH, steel, mass=0.01)
    centre = np.array(door_point(TUBE_FROM_HINGE, TUBE_H, TUBE_LENGTH / 2))
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 20, endpoint=False)):
        g = add(
            door,
            f"env_tube{i}",
            box,
            (TUBE_LENGTH / 2, 0.002, TUBE_R * np.pi / 20),
            centre + [0, TUBE_R * np.cos(a), TUBE_R * np.sin(a)],
            black,
            mass=0.01,
        )
        g.quat = [np.cos(a / 2), np.sin(a / 2), 0, 0]
    part("env_cam", LOCK_H - 0.03, LOCK_H + 0.03, 0.55, DOOR_W - 0.015, 0, 0.03, steel, mass=0.01)
    wide, reach, high = HANDLE_SIZE
    handle = door_point(DOOR_W + reach / 2, LOCK_H, -HANDLE_DEPTH)
    add(
        door,
        "env_handle",
        box,
        (wide / 2, reach / 2, high / 2),
        handle,
        [0.9, 0.8, 0.2, 1],
        mass=0.01,
    )

    # the module, on the door
    module = door.add_body(name="module")
    parts = scan_parts()
    for i, points in enumerate(parts):
        spec.add_mesh(name=f"module{i}", uservert=points.ravel().tolist())
        add(
            module,
            f"env_module{i}",
            mesh,
            None,
            [0, 0, 0],
            [0.2, 0.6, 0.35, 1],
            meshname=f"module{i}",
            mass=MODULE_MASS / len(parts),
        )

    stud = door_point(STUD_FROM_HINGE, STUD_H)
    along_x = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    add(
        door,
        "env_stud",
        cyl,
        (0.003, STUD_TIP / 2),
        [STUD_TIP / 2, *stud[1:]],
        steel,
        quat=along_x,
        mass=0.01,
    )
    spec.add_mesh(name="nut", uservert=hexagon(NUT_FLATS, NUT_SEAT, NUT_SEAT + NUT_HEIGHT))
    add(door, "env_nut", mesh, None, [0, *stud[1:]], [0.95, 0.95, 1, 1], meshname="nut", mass=0.003)
    door.add_site(name="nut", pos=[STUD_TIP, *stud[1:]])
    door.add_site(name="handle", pos=[handle[0], handle[1] - reach / 2, handle[2]])
    door.add_site(name="tube", pos=door_point(TUBE_FROM_HINGE, TUBE_H))

    # the tool on the flange
    flange = spec.body("tool0")
    silver, dark = [0.85, 0.85, 0.87, 1], [0.1, 0.1, 0.11, 1]
    mount = ADAPTER + QUICK_CHANGER
    add(
        flange,
        "adapter",
        cyl,
        (0.045, ADAPTER / 2),
        (0, 0, ADAPTER / 2),
        silver,
        robot=True,
        mass=0.1,
    )
    add(
        flange,
        "changer",
        cyl,
        (0.0355, QUICK_CHANGER / 2),
        (0, 0, ADAPTER + QUICK_CHANGER / 2),
        [0.2, 0.4, 0.8, 1],
        robot=True,
        mass=0.06,
    )
    add(flange, "neck", cyl, (0.0355, 0.027), (0, 0, mount + 0.027), silver, robot=True, mass=0.3)
    add(
        flange,
        "gripper",
        box,
        (0.045, 0.030, (PLATFORM - 0.054) / 2),
        (0, 0, mount + (PLATFORM + 0.054) / 2),
        silver,
        robot=True,
        mass=0.8,
    )
    length = BODY - PLATFORM
    for name, sign in (("finger_l", -1), ("finger_r", 1)):
        finger = flange.add_body(name=name, pos=[0, 0, mount + PLATFORM], gravcomp=1)
        finger.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[sign, 0, 0],
            range=[GRIP_MIN / 2, GRIP_MAX / 2],
            limited=True,
            damping=20,
        )
        add(
            finger,
            name,
            box,
            (FINGER[0] / 2, FINGER[1] / 2, length / 2),
            (sign * FINGER[0] / 2, 0, length / 2),
            dark,
            robot=True,
            mass=0.05,
        )
    add(
        flange,
        "camera",
        box,
        np.array(CAMERA_SIZE) / 2,
        (-CAMERA_OFFSET, 0, CAMERA_Z),
        silver,
        robot=True,
        mass=0.39,
    )
    flange.add_camera(
        name="wrist",
        pos=[-CAMERA_OFFSET, 0, CAMERA_Z + 0.015],
        xyaxes=[0, 1, 0, 1, 0, 0],
        fovy=CAMERA_FOVY,
    )
    flange.add_site(name="fingertip", pos=[0, 0, FINGERTIP])
    add(
        flange,
        "socket",
        cyl,
        (SOCKET_R, (SOCKET_TIP - FINGERTIP) / 2),
        (0, 0, (SOCKET_TIP + FINGERTIP) / 2),
        [0.9, 0.5, 0.1, 0],
        robot=True,
        solid=False,
    )

    # servos: the arm (UR's torque limits), the fingers (20-80 N), the door closer
    wrist3 = spec.joint("wrist_3_joint")
    wrist3.range = np.radians([-CABLE_WRIST3, CABLE_WRIST3])
    for name, kp, effort in zip(JOINTS, KP, UR_EFFORT, strict=True):
        act = spec.add_actuator(
            name=name, target=f"{name}_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT
        )
        act.set_to_position(kp=kp, dampratio=1.0)
        act.forcelimited, act.forcerange = True, [-effort, effort]
    for name in ("finger_l", "finger_r"):
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=4000, dampratio=1.0)
        act.forcelimited, act.forcerange = True, [-40, 40]
    closer = spec.add_actuator(
        name="door_closer", target="door_open", trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    closer.ctrllimited, closer.ctrlrange = True, [-100, 100]

    slider = spec.add_actuator(
        name="door_angle_deg", target="door_open", trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    slider.gear = [0] * 6
    slider.ctrllimited, slider.ctrlrange = True, [0, 120]

    model = spec.compile()
    if xml:  # must lie next to the arm meshes
        xml.write_text(spec.to_xml())
    data = mujoco.MjData(model)
    pose(model, data, HOME, cfg["door_open"], GRIP_MAX)
    return model, data


def pose(model, data, q, door_deg: float | None = None, grip: float | None = None) -> None:
    """Put the arm (and door, and fingers) somewhere, without physics."""
    import mujoco

    for name, value in zip(JOINTS, q, strict=True):
        data.joint(f"{name}_joint").qpos = value
        data.actuator(name).ctrl = value
    if door_deg is not None:
        data.joint("door_open").qpos = np.radians(door_deg)
        data.actuator("door_angle_deg").ctrl = door_deg
    if grip is not None:
        for name in ("finger_l", "finger_r"):
            data.joint(name).qpos = data.actuator(name).ctrl = grip / 2
    data.actuator("door_closer").ctrl = -CLOSING_N * DOOR_W
    mujoco.mj_forward(model, data)


def touching(model, data) -> set[str]:
    """What the arm or tool is penetrating."""
    found = set()
    for c in data.contact:
        names = [model.geom(g).name for g in (c.geom1, c.geom2)]
        env = [n.startswith("env_") for n in names]
        if c.dist < -0.0005 and env[0] != env[1]:
            found.add(names[env.index(True)][4:].rstrip("0123456789"))
        elif c.dist < -0.0005 and not any(env):
            found.add("itself")
    return found


def reach(model, data, target: str) -> str:
    """Tool straight at the nut (into the door) or at the handle: many rolls and arm postures."""
    door = data.body("door").xmat.reshape(3, 3)
    axis = -door[:, 0] if target == "nut" else door[:, 1]
    length = SOCKET_TIP if target == "nut" else FINGERTIP - 0.02
    pos = data.site(target).xpos.copy()  # the stud tip, the handle's face
    socket = model.geom("socket")
    mounted = target == "nut"
    socket.contype, socket.conaffinity = (1, 3) if mounted else (0, 0)
    socket.rgba[3] = float(mounted)
    side = np.cross(axis, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    rng = np.random.default_rng(0)
    best = None
    grip = None if mounted else GRIP_MIN + 0.01
    for attempt in range(4):
        for roll in np.radians(range(0, 360, 30)):
            x = np.cos(roll) * side + np.sin(roll) * np.cross(axis, side)
            t = np.eye(4)
            t[:3, :3] = np.column_stack([x, np.cross(axis, x), axis])
            t[:3, 3] = pos
            seed = rng.uniform(-np.pi, np.pi, 6) if attempt else HOME
            q = ik(matrix_to_posture(t), seed, [0, 0, length, 0, 0, 0], iterations=120)
            if q is None:
                continue
            q = (np.array(q) + np.pi) % (2 * np.pi) - np.pi
            pose(model, data, q, grip=grip)
            hits = touching(model, data) - {"handle"}
            if mounted:
                hits -= {"nut", "stud"}  # the socket goes over them
            if best is None or (len(hits), abs(q[5])) < (len(best[1]), abs(best[0][5])):
                best = (q, hits)
            if not hits and abs(q[5]) <= np.radians(45):
                break
        if best and not best[1] and abs(best[0][5]) <= np.radians(90):
            break
    if best is None:
        return f"{target}: NOT reachable"
    pose(model, data, best[0], grip=grip)
    x, y, z = data.site(target).xpos
    where = f"at x={x:+.2f} y={y:+.2f} z={z:+.2f}"
    if not (abs(x) <= 1.4 and abs(y) <= 1.4 and 0.05 <= z <= 1.6):
        where += " (OUTSIDE the server's workspace box)"
    if best[1]:
        return f"{target} {where}: every posture tried touches {', '.join(sorted(best[1]))}"
    joints = np.degrees(best[0]).round().astype(int).tolist()
    return f"{target} {where}: reachable and clear, joints (deg) {joints}"


def main() -> None:
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--xml", action="store_true")
    parser.add_argument("--shot")
    parser.add_argument("--azimuth", type=float, default=-35)
    parser.add_argument("--door", type=float, help="door angle in degrees")
    args = parser.parse_args()
    cfg = {} if args.door is None else {"door_open": args.door}
    out = ARM_XML.with_name("cell.xml") if args.xml else None
    model, data = build(cfg, out)
    print(
        "machine position:",
        "fitted from the robot" if FIT.exists() else "PDF tape + photo estimates (sideways +-4 cm)",
    )

    used = dict(settings(), **cfg)
    print(f"lean: back {used['tilt_back_deg']:.1f}, to lock side {used['tilt_side_deg']:.1f} deg")
    if out:
        print(f"wrote {out}")
    if args.check:
        for target in ("handle", "nut"):
            if target == "handle":
                pose(model, data, HOME, 0.0)
            else:
                pose(model, data, HOME, dict(settings(), **cfg)["door_open"])
            print(reach(model, data, target))
    if args.shot:
        from PIL import Image

        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.1, -0.8, 0.25]
        camera.distance, camera.azimuth, camera.elevation = 3.6, args.azimuth, -18
        with mujoco.Renderer(model, 1000, 1400) as renderer:
            renderer.update_scene(data, camera)
            Image.fromarray(renderer.render()).save(args.shot)
        print(f"wrote {args.shot}")
    if args.xml or args.check or args.shot:
        return

    import time

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.1, -0.8, 0.25]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.6, -35, -18
        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                if args.physics:
                    for _ in range(8):
                        mujoco.mj_step(model, data)
                else:  # sliders move things directly
                    pose(
                        model,
                        data,
                        [data.actuator(n).ctrl[0] for n in JOINTS],
                        data.actuator("door_angle_deg").ctrl[0],
                        2 * data.actuator("finger_l").ctrl[0],
                    )
            viewer.sync()
            time.sleep(max(0.0, 0.016 - (time.time() - start)))


if __name__ == "__main__":
    main()
