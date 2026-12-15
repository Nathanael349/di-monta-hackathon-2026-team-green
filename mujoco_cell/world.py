"""
The cell in MuJoCo: the UR20 on its table, the Schmalz suction gripper and the D455 on the wrist,
and the cabinet with its door. Desk only.

World frame = the robot controller's *Base* frame (m), the frame of ``hw.tcp_posture()``.
Every value says where it comes from: TAPE (our tape measure), PHOTO, SHEET (datasheet),
CALIB (our camera calibration, slot 8.12.) or GUESS (measure it).
The table, the machine and its door are the CAD in ``models/`` (mm, y up), placed as in
``di.monta_Master_Assembly.stl``. The door is latched shut: turning the knob on its lock side,
by pushing its top back, releases it (``Latch``); shutting it latches it again. ``suction``
grips the door with the cup. Not modelled: the cabinet's 4 deg lean, cables.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from team_solution.sim_hw import TWOFG_RANGE_MM

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "models"  # the organisers' CAD of the cell
ARM_XML = ROOT / "data/ur20_mujoco/ur20.xml"  # `make mujoco-model`
HAND_EYE = ROOT / "data/hand_eye.json"  # `make calib`, if present it replaces T_FLANGE_CAM

# --- table and robot. Assembly frame (mm): floor y = 0, the table's centre x = z = 0,
# the machine in +z. The robot isn't in the assembly: its base is placed by tape and photo.
TABLE_H, TABLE_D = 680.0, 510.0  # CAD
BASE_TO_EDGE = 125.0  # PHOTO: base axis -> table edge facing the machine, middle of the long side
BASE_PLATE = 15.0  # GUESS: mounting plate under the base
FLOOR = -(TABLE_H + BASE_PLATE) / 1000
# assembly -> world (m): x stays, the machine side +z becomes -y, y up becomes z
R_WORLD_ASM = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
BASE_IN_ASM = np.array([0.0, TABLE_H + BASE_PLATE, TABLE_D / 2 - BASE_TO_EDGE])

# --- machine: body and door parts -> assembly, turned 180 deg about y to face the table
R_ASM_MACHINE = np.diag([-1.0, 1, -1])
MACHINE_IN_ASM = np.array([-216.5, 0.0, 1500.0])  # CAD: fits the assembly to ~2 mm
HINGE = np.array([-302.5, 0.0, 0.0])  # CAD, door part: back edge away from the knob, at the
# cabinet's front frame (both 605 mm wide, 235-1915 mm above the floor)
DOOR_FRONT = 114.7  # CAD, door part z: its front face
DOOR_MASS = 25.0  # GUESS
# the knob: a plate (80 high, 25 deep, 10 thick) on a stem out of the door's lock-side edge. It
# turns about the stem: pushing its top back (towards the cabinet) releases the latch. Door part
KNOB_PIVOT = np.array([322.5, 1245.0, 37.5])  # CAD: where the stem meets the plate
KNOB_RANGE = np.radians([-2.0, 30.0])  # GUESS: + = top pushed back
KNOB_UNLOCK = np.radians(15.0)  # GUESS: the top pushed back this far releases the latch
KNOB_SPRING = 0.5  # GUESS: N m/rad back to rest
DOOR_POP = np.radians(10.0)  # GUESS: released, the latch's spring pushes the door open this far
POP_SPRING = 60.0  # GUESS: N m/rad, while the door is open less than DOOR_POP
DOOR_FRICTION = 4.0  # GUESS: N m in the hinges and the seal; stops the door near DOOR_POP
# GUESS: the door gives square to its hinge (the hinge's play, the panel, the fingers' pads, the
# knob's play, all in one): a spring on two slides under the hinge (knob cell only). Rigid, a
# 0.1 mm step off the door's arc pulled 80 N; on 10.12. the door went to 80 deg with <= 54 N on
# a hinge known to ~1 cm. The knob task measures it on the door (knob.probe)
DOOR_PLAY_STIFF = 15e3  # N/m
DOOR_PLAY_DAMP = 300.0  # N s/m
DOOR_PLAY_RANGE = 0.008  # m
SUCTION_REACH = 0.01  # GUESS: the vacuum grips a surface this close to the cup (m)

# --- end effector: Schmalz ECBPi 12 24V-DC M12-8 (10.03.01.00314), on the flange axis
FLANGE_PLATE = 0.010  # GUESS: adapter plate flange -> ECBPi
ECBPI_D, ECBPI_L, ECBPI_MASS = 0.076, 0.0886, 0.775  # SHEET: body diameter, length, kg
CUP_D, CUP_L = 0.030, 0.025  # GUESS: the suction cup (not part of the ECBPi)
TCP_Z = FLANGE_PLATE + ECBPI_L + CUP_L  # flange -> cup tip

# --- camera: Intel RealSense D455 colour stream
INTRINSICS = {  # CALIB: reported by the camera in every frame of slot 8.12.
    "width": 1280,
    "height": 720,
    "fx": 647.171142578125,
    "fy": 646.3455200195312,
    "cx": 643.6538696289062,
    "cy": 369.5172119140625,
}
# CALIB 10.12.: hand-eye, OpenCV camera frame (x right, y down, z forward). ChArUco 24 mm (the
# board printed at 96 %), 18 views, 0.79 px rms bundle-adjusted (data/session_20261210). The
# 8.12. one was 7.8 deg off. team_solution.cabinet.CALIBRATED_T_FLANGE_CAM: the same
T_FLANGE_CAM = np.array(
    [
        [-0.01459, -0.99973, -0.01826, -0.07482],
        [0.99989, -0.01458, -0.00056, 0.01122],
        [0.00029, -0.01826, 0.99983, 0.01286],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
CAMERA_BOX = (0.124, 0.029, 0.026)  # SHEET: width, height, depth (x, y, z of the camera frame)
DEPTH_RANGE = (0.4, 6.0)  # SHEET: the D455 reads no depth outside this (m)

# --- the T-handle lock (``build(lock="thandle")``): the cabinet's lock as on the robot, in place of
# the CAD's rocker plate on the door's lock-side edge. A T: a black bar on a stem out of the edge,
# the stem (its axis, square to the edge) in the bar's middle, the silver key cylinder on the
# bar's front on the axis. Sizes: team_solution/knob.yaml (our measurements), shared with the task.
# Door frame (m): x out of that edge, y up, z out of the front. The lock's frame: z out of the
# edge (its axis), y up, x = y cross z (towards the cabinet)
KNOB_FILE = ROOT / "team_solution/knob.yaml"
# where the axis meets the edge: the CAD's stem, 1245 mm up and 37.5 mm deep; the edge is flat at
# x 605 mm (CAD, by ray)
THANDLE_AXIS = np.array([0.605, 1.245, 0.0375])
THANDLE_ROT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # lock -> door
THANDLE_PLATE = (0.050, 0.100, 0.003)  # PHOTO 10.12.: the lock's plate: width, height, thick
THANDLE_DISC_T = 0.001  # the disc's thickness, proud of the bar
# the ArUco marker on the edge (build's aruco; team_solution.knob_workflow's defaults): the black
# square's side (m), and its centre this far under the knob's axis, below the lock's plate
ARUCO = {"dict": "DICT_4X4_50", "id": 0, "side": 0.05, "below": 0.12}

# --- the latch on the robot's table (build's base_latch): our CAD, di.monta_01-005 (mm; its
# frame: the mount plate's face centre, z out of it, y along the bolt towards the block, x = y
# cross z). The plate is bolted to the side face of an aluminium profile from the table, under
# the door's sweep: the bolt and the block point up, the block's angled face on top, facing the
# door as it comes. The door's lower edge slides over the angled face and pushes the block down
# into the bracket (sprung up again: "latch_push"); past, the block springs up behind the door
# and its back face (CAD z = 40.8 mm, the plate's side) lies on the door's inner face, its magnet
# holding it; the bracket turns on the bolt ("latch_yaw") to lie flat to the door. An ArUco marker
# on the angled face: team_solution.latch_workflow finds the door's inner face by it
BASE_LATCH_DIR = ROOT / "models/base_latch"  # latch_plate (+ bolt), latch_bracket, latch_block
BASE_LATCH_DOOR_DEG = 100.0  # GUESS: the door is caught this far open (the arm reaches 115)
# the cabinet the latch is fitted to (cabinet_offset's DX DY YAW): 11.12.'s, where the knob
# workflow runs in the sim (mujoco_cell.latch_demo's default); moved, the latch stays on the table
BASE_LATCH_CABINET = (0.0571, 0.0336, -1.594)
BASE_LATCH_ALONG = 0.40  # GUESS: m, the block's middle from the hinge along the door
BASE_LATCH_OVERLAP = 0.030  # GUESS: m, the block's top above the door's lower edge
BASE_LATCH_GAP = 0.001  # m: the block's back off the caught door's inner face
BASE_LATCH_BOLT = (0.0, 0.0175)  # CAD: the bolt's axis, x and z (latch frame, m)
BASE_LATCH_BACK = 0.0408  # CAD: the block's back face (on the door), z
BASE_LATCH_TOP = 0.1275  # CAD: the block's top, y
BASE_LATCH_PROFILE = 0.080  # CAD: the aluminium profile's section (square), behind the plate
BASE_LATCH_PUSH_SPRING = 200.0  # GUESS: N/m, the block back up (6 N pushed 30 mm)
BASE_LATCH_PUSH_RANGE = (0.0, 0.045)  # GUESS: m, how far the block goes down into the bracket
BASE_LATCH_YAW_SPRING = 0.3  # GUESS: N m/rad, the bracket back to where it was mounted
BASE_LATCH_YAW_RANGE = np.radians([-30.0, 30.0])  # GUESS
BASE_LATCH_MAGNET = 40.0  # GUESS: N, the magnet's pull on the door within its reach
BASE_LATCH_MAGNET_REACH = 0.015  # GUESS: m
# CAD: the angled face's flat (55 x 52 mm, its normal 30 deg off the bolt): its centre, normal
BASE_LATCH_FACE = (np.array([0.0, 0.1129, 0.0768]), np.array([0.0, 0.866, 0.5]))
BASE_LATCH_ARUCO = {"dict": "DICT_4X4_50", "id": 1, "side": 0.035}  # fits the flat with margin


def knob_size(path=None) -> dict:
    """``knob.yaml`` in m: ``width``, ``length``, ``thickness`` (the bar), ``disc_height`` (the
    disc's face above the edge), ``disc_diameter``, ``gripper_tips`` (flange -> fingertips),
    ``gripper_open_gap`` (the fingers' gap, open); and ``gap``, plate -> the bar's back."""
    import yaml

    raw = yaml.safe_load(open(path or KNOB_FILE))
    out = {k[:-3]: float(v) / 1000 for k, v in raw.items()}
    out["gap"] = out["disc_height"] - THANDLE_PLATE[2] - out["thickness"] - THANDLE_DISC_T
    if out["gap"] < 0.002:
        raise ValueError(f"knob.yaml: disc_height_mm {raw['disc_height_mm']} leaves no stem "
                         f"between the plate and the bar")  # fmt: skip
    return out


# REAL 10.12.: the lock turns only clockwise seen from the robot (- about the axis out of the
# edge: + is counter-clockwise, the top towards the door's front). Counter-clockwise it is blocked
# at once (a protective stop). Clockwise it was open at 9.4 deg, where it stiffened: its end stop
THANDLE_RANGE = np.radians([-10.0, 0.5])
THANDLE_UNLOCK = np.radians(-8.0)  # GUESS within the real 0-9.4: turned this far, it's open
THANDLE_SPRING = 0.3  # GUESS: N m/rad back to rest
THANDLE_ARMATURE = 0.01  # GUESS: kg m^2, the latch's works; it also stiffens the fingers' hold
# REAL 11.12.: the knob has play along its axis: pushed into the door (~18 N, the radial force
# stayed at 14-19 N however far the hinge fit moved the arc, open3), it slides in. Pushed in too
# far, the lock locks and only a key opens the door. The joint "knob_in" (m, + into the door)
KNOB_PUSH = 18.0  # N: the friction it slides in against (REAL 11.12.)
KNOB_TRAVEL = 0.006  # GUESS: m, the most it goes in
KNOB_KEYED = 0.003  # GUESS: m in, past this the lock is keyed: the door stays shut
KNOB_BACK = 300.0  # GUESS: N/m, a weak spring back out (1.8 N at the end: it stays in)
KNOB_STICK = 5e4  # N/m: stuck, the friction holds the knob as this stiff a spring (0.36 mm at
# KNOB_PUSH); past KNOB_PUSH it slides (``Latch``: MuJoCo's frictionloss creeps under a steady
# load: 8 N pushed it fully in within 2 s)

# --- end effector, ``build(gripper="2fg7")``: OnRobot 2FG7, as on the cell (REAL 10.12.): the
# fingers mounted inwards. The sim's server is the old one, configured for outwards
# (team_solution.sim_hw's 33-71 mm range): it reports the gap plus TWOFG_READING (33.9 with the
# fingers touching). The robot's reports the real gap since 14.12. (0-37 mm); the task reads
# which from the range the server reports (team_solution.knob.reading_from). Flange ->
# fingertips ``gripper_tips_mm`` (the label on it: 16 + 99 + 45 mm); the open gap
# ``gripper_open_gap_mm``: both in knob.yaml. How the 1.1 kg splits is a GUESS. Tool0: they
# close along x
TWOFG_TIP = knob_size()["gripper_tips"]
TWOFG_OPEN = knob_size()["gripper_open_gap"]  # m between the fingers, open (REAL 37.1 mm)
TWOFG_READING = TWOFG_RANGE_MM[1] - 1000 * TWOFG_OPEN  # mm: the server's widest (71) - the gap
TWOFG_FINGER = (0.008, 0.018, 0.045)  # each: thickness (x), width (y), length (z)
TWOFG_BODY = (0.090, 0.071, TWOFG_TIP - TWOFG_FINGER[2])  # x, y, z from the flange (16 + 99)
TWOFG_MASS = 1.1
TWOFG_TCP = TWOFG_TIP - 0.006  # flange -> the middle of the finger pads, 6 mm short of the tips
# GUESS: the pads' friction (rubber): they hold 2 x MU x the grip force pulled along them. REAL:
# 40 N held the knob against 123 N at its end stop, and slipped from 70 deg of door
TWOFG_PAD_MU = 1.0


GREY, STEEL = [0.55, 0.55, 0.55, 1], [0.7, 0.72, 0.75, 1]
DARK, WALL = [0.15, 0.16, 0.19, 1], [0.35, 0.36, 0.4, 1]


def asm_to_world(rot: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A pose in the assembly (rotation, mm) as a world pose (rotation, m)."""
    return R_WORLD_ASM @ rot, R_WORLD_ASM @ (pos - BASE_IN_ASM) / 1000


def quat(rot: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot).ravel())
    return q


def hand_eye() -> np.ndarray:
    """``T_flange_cam``: ``data/hand_eye.json`` if it exists, else the calibration above."""
    if HAND_EYE.exists():
        return np.array(json.loads(HAND_EYE.read_text())["extrinsics"], float)
    return T_FLANGE_CAM.copy()


def mujoco_camera_quat(r_cv: np.ndarray) -> np.ndarray:
    """MuJoCo cameras look along -z with y up: the OpenCV frame turned 180 deg about x."""
    return quat(r_cv @ np.diag([1.0, -1.0, -1.0]))


def cabinet_offset(dx: float = 0.0, dy: float = 0.0, yaw_deg: float = 0.0,
                   lean_away_deg: float = 0.0, lean_x_deg: float = 0.0) -> np.ndarray:  # fmt: skip
    """
    4x4: the cabinet where it stands, if not where the CAD has it: moved ``dx``, ``dy`` (m),
    turned ``yaw_deg`` about the vertical, and leaning: its top ``lean_away_deg`` away from the
    robot (-y), ``lean_x_deg`` towards +x. It pivots on the floor under its door's front centre.
    """
    r_m, p_m = asm_to_world(R_ASM_MACHINE, MACHINE_IN_ASM)
    c = p_m + r_m @ np.array([0.0, 0.0, DOOR_FRONT]) / 1000  # on the floor
    rx, ry, rz = np.radians([lean_away_deg, lean_x_deg, yaw_deg])
    turn = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    away = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    side = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    t = np.eye(4)
    t[:3, :3] = turn @ away @ side
    t[:3, 3] = c + [dx, dy, 0] - t[:3, :3] @ c
    return t


def build(door_deg: float = 0.0, t_flange_cam: np.ndarray | None = None, markers=(),
          cabinet: np.ndarray | None = None, lock: str = "rocker", gripper: str = "ecbpi",
          knob_shift=(0.0, 0.0), knob_file=None, hinge_shift=(0.0, 0.0),
          aruco: dict | None = None, base_latch: bool = False, team_parts: bool = False,
          arm_tools=()):  # fmt: skip
    """
    Compiled ``(model, data)`` with the arm at home and the door at ``door_deg``.
    ``markers``: world points to show as small red spheres (checks, debugging).
    ``cabinet``: 4x4 that moves the cabinet from where the CAD has it (``cabinet_offset``).
    ``lock``: "rocker" (the CAD's knob plate on the door's edge) or "thandle" (a T-handle there,
    ``THANDLE_*``), moved ``knob_shift`` (m: towards the door's front, up) from where
    ``THANDLE_AXIS`` has it, sized by ``knob_file`` (default ``KNOB_FILE``). ``gripper``:
    "ecbpi" (suction) or "2fg7" (``TWOFG_*``). ``hinge_shift``: the hinge's axis moved (m, in
    the door's frame: towards the knob, out of the door's front) with the shut door where it
    was: the door swings about another line than the CAD's (REAL 11.12.: the fit moved it ~2 cm)
    ``aruco``: an ArUco marker on the door's lock-side edge, below the knob (``ARUCO``'s keys):
    what ``team_solution.knob_workflow`` finds the knob's side face by. ``base_latch``: the
    latch on the robot's table that catches the door at ``BASE_LATCH_DOOR_DEG`` (``BaseLatch``).
    ``team_parts``: the team's cell model's parts (``team_parts``): the sensor module, its tube
    and holder, the ledges, the stud and nut on the door's inner side; the quick changer under
    the 2FG7; the screw remover and a spare fork waiting on the robot's table. ``arm_tools``:
    ("fork", "nut_runner") on the flange, to look at only.
    """
    if lock not in ("rocker", "thandle") or gripper not in ("ecbpi", "2fg7"):
        raise ValueError(f"lock {lock!r}, gripper {gripper!r}")
    if not ARM_XML.exists():
        raise FileNotFoundError(f"no {ARM_XML.relative_to(ROOT)}: run `make mujoco-model`")
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    w, h = INTRINSICS["width"], INTRINSICS["height"]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(w, 1400), max(h, 1000)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.body("base_link").quat = [0, 0, 0, 1]  # the world becomes the controller's Base frame
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1  # the arm is driven kinematically; no sagging between updates
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER

    def cad(body, name, file, rot, pos, rgba, mesh=None, **more):
        if mesh is None:
            spec.add_mesh(name=name, file=str(CAD / f"di.monta_{file}.stl"), scale=[0.001] * 3)
        else:  # (vertices mm, faces)
            spec.add_mesh(name=name, uservert=(mesh[0] / 1000).ravel(), userface=mesh[1].ravel())
        return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                             pos=pos, quat=quat(rot), rgba=rgba, **more)  # fmt: skip

    world = spec.worldbody
    world.add_light(pos=[0, -0.5, 2.0], dir=[0, -0.3, -1])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1],
                   pos=[0, 0, FLOOR], rgba=GREY)  # fmt: skip
    # contacts use each part's convex hull: the table and the cabinet are solid blocks
    cad(world, "table", "02-002-Robot_Mount_Table", *asm_to_world(np.eye(3), np.zeros(3)), STEEL)
    plate = BASE_PLATE / 1000
    world.add_geom(name="base_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, plate / 2],
                   pos=[0, 0, -plate / 2], rgba=STEEL)  # fmt: skip
    r_machine, p_machine = asm_to_world(R_ASM_MACHINE, MACHINE_IN_ASM)
    if cabinet is not None:
        r_machine = cabinet[:3, :3] @ r_machine
        p_machine = cabinet[:3, :3] @ p_machine + cabinet[:3, 3]
    machine = cad(world, "machine", "02-010_machine_body", r_machine, p_machine, WALL)
    if team_parts:  # the module (free) is inside its hull while the door is shut
        from mujoco_cell import team_parts as tp

        machine.contype, machine.conaffinity = tp.MACHINE_BITS

    # door: hinged at its outer edge, opens towards the robot (0 = shut)
    hs = np.array([hinge_shift[0], 0.0, hinge_shift[1]], float)  # door frame
    door = world.add_body(name="door", pos=p_machine + r_machine @ (HINGE / 1000 + hs),
                          quat=quat(r_machine))  # fmt: skip
    if lock != "rocker":  # the knob task holds the door: it gives square to its hinge
        for name, ax in (("door_play_x", [1, 0, 0]), ("door_play_z", [0, 0, 1])):
            door.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax,
                           range=[-DOOR_PLAY_RANGE, DOOR_PLAY_RANGE], limited=True,
                           stiffness=DOOR_PLAY_STIFF, damping=DOOR_PLAY_DAMP)  # fmt: skip
    door.add_joint(name="door", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0],
                   range=np.radians([0, 120]), limited=True, damping=5.0,
                   frictionloss=DOOR_FRICTION, springref=DOOR_POP)  # fmt: skip
    panel, plate = _door_and_knob()
    cad(door, "door_panel", "", np.eye(3), -HINGE / 1000 - hs, DARK, mesh=panel, mass=DOOR_MASS)
    spec.add_exclude(bodyname1="world", bodyname2="door")  # it rests shut against the cabinet
    if lock == "rocker":
        knob = door.add_body(name="knob", pos=(KNOB_PIVOT - HINGE) / 1000 - hs)
        knob.add_joint(name="knob", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0],
                       range=KNOB_RANGE, limited=True, stiffness=KNOB_SPRING, damping=0.02,
                       armature=1e-4)  # fmt: skip
        cad(knob, "knob", "", np.eye(3), np.zeros(3), STEEL, mesh=plate, mass=0.05)
    else:
        _thandle(door, np.asarray(knob_shift, float), knob_size(knob_file), hs)
    if aruco is not None:
        _aruco(spec, door, {**ARUCO, **aruco}, hs)
    if team_parts:
        from mujoco_cell import team_parts as tp

        tp.door_inner(spec, door, hs)
        tp.table_tools(spec)
    spec.add_exclude(bodyname1="world", bodyname2="knob")
    if base_latch:
        _base_latch(spec, world)
    eq = mujoco.mjtEq
    spec.add_equality(name="door_lock", type=eq.mjEQ_JOINT, name1="door",
                      objtype=mujoco.mjtObj.mjOBJ_JOINT, active=door_deg == 0)  # fmt: skip
    spec.add_equality(name="suction", type=eq.mjEQ_CONNECT, name1="tool0", name2="door",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)  # fmt: skip

    tool0 = spec.body("tool0")
    if gripper == "ecbpi":  # Schmalz ECBPi with its suction cup, along the flange's z axis
        z = FLANGE_PLATE + ECBPI_L / 2
        tool0.add_geom(name="flange_plate", type=cyl, size=[0.035, FLANGE_PLATE / 2, 0],
                       pos=[0, 0, FLANGE_PLATE / 2], rgba=STEEL, mass=0.1)  # fmt: skip
        tool0.add_geom(name="ecbpi", type=cyl, size=[ECBPI_D / 2, ECBPI_L / 2, 0], pos=[0, 0, z],
                       rgba=[0.2, 0.45, 0.75, 1], mass=ECBPI_MASS)  # fmt: skip
        tool0.add_geom(name="cup", type=cyl, size=[CUP_D / 2, CUP_L / 2, 0],
                       pos=[0, 0, TCP_Z - CUP_L / 2], rgba=[0.1, 0.1, 0.1, 1],
                       mass=0.02)  # fmt: skip
        tool0.add_site(name="tcp", pos=[0, 0, TCP_Z], size=[0.004, 0, 0], rgba=[1, 0, 0, 1])
    else:
        if team_parts:
            from mujoco_cell import team_parts as tp

            _twofg(tool0, start=tp.changer(tool0))
        else:
            _twofg(tool0)
        # the fingers hold the knob: welded to it while they grip (server: MujocoHardware)
        spec.add_equality(name="grip", type=eq.mjEQ_WELD, name1="tool0", name2="knob",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                          solref=[0.005, 1.0])  # fmt: skip

    if arm_tools:
        from mujoco_cell import team_parts as tp

        tp.arm_tools(spec, tool0, tuple(arm_tools))

    # D455: placed by the hand-eye calibration, with the colour stream's intrinsics
    t = hand_eye() if t_flange_cam is None else np.asarray(t_flange_cam, float)
    cam_body = tool0.add_body(name="d455", pos=t[:3, 3], quat=mujoco_camera_quat(t[:3, :3]))
    bw, bh, bd = CAMERA_BOX  # in the MuJoCo camera frame: x right, y up, z backwards
    cam_body.add_geom(name="d455_body", type=box, size=[bw / 2, bh / 2, bd / 2],
                      pos=[0, 0, bd / 2], rgba=[0.12, 0.12, 0.13, 1], mass=0.39)  # fmt: skip
    cam = cam_body.add_camera(name="d455")
    cam.resolution = [w, h]
    cam.sensor_size = [w * 1e-6, h * 1e-6]  # any size: focal and principal are given in pixels
    cam.focal_pixel = [INTRINSICS["fx"], INTRINSICS["fy"]]
    # MuJoCo: offset from the image centre, sign flipped; OpenCV: pixel centres at integers
    cam.principal_pixel = [
        -(INTRINSICS["cx"] - (w - 1) / 2),
        -(INTRINSICS["cy"] - (h - 1) / 2),
    ]

    for i, p in enumerate(markers):
        world.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0],
                       pos=p, rgba=[1, 0, 0, 1], contype=0, conaffinity=0)  # fmt: skip

    model = spec.compile()
    if gripper != "ecbpi":
        # set_fingers moves the finger geoms; the mid-phase culls by each geom's box from the
        # compile (the fingers open): closed, they went through the knob untouched
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    data = mujoco.MjData(model)
    data.qpos[arm_qpos_index(model)] = HOME
    data.qpos[model.joint("door").qposadr[0]] = np.radians(door_deg)
    if team_parts:
        from mujoco_cell import team_parts as tp

        tp.place_module(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def _thandle(door, shift: np.ndarray, size: dict, hs=np.zeros(3)) -> None:
    """The T-handle on the door's lock-side edge (``knob.yaml``'s ``size``): the body "lock" (its
    frame: ``THANDLE_ROT``) with the plate, and on it the body "knob" (stem, bar, the "disc"),
    which turns about the joint "knob": the lock's z, out of the edge, and slides in along it
    (the joint "knob_in", ``KNOB_*``). ``hs``: the hinge's shift (``build``)."""
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    lock = door.add_body(name="lock", pos=THANDLE_AXIS + [0.0, shift[1], shift[0]] - hs,
                         quat=quat(THANDLE_ROT))  # fmt: skip
    pw, pl, pd = size["width"], size["length"], size["thickness"]
    plate_w, plate_h, plate_t = THANDLE_PLATE
    lock.add_geom(
        name="knob_plate",
        type=box,
        size=[plate_w / 2, plate_h / 2, plate_t / 2],
        pos=[0, 0, plate_t / 2],
        rgba=[0.06, 0.06, 0.07, 1],
    )  # fmt: skip  REAL: black
    knob = lock.add_body(name="knob")
    knob.add_joint(name="knob_in", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, -1],
                   range=[0.0, KNOB_TRAVEL], limited=True, solref_limit=[0.004, 1.0],
                   stiffness=KNOB_BACK, damping=60.0, armature=0.3)  # fmt: skip
    knob.add_joint(name="knob", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                   range=THANDLE_RANGE, limited=True, stiffness=THANDLE_SPRING, damping=0.05,
                   armature=THANDLE_ARMATURE)  # fmt: skip
    back = plate_t + size["gap"]
    knob.add_geom(name="knob_stem", type=cyl, size=[0.006, back / 2, 0], pos=[0, 0, back / 2],
                  rgba=[0.05, 0.05, 0.05, 1], mass=0.01)  # fmt: skip
    # the bar: rounded along its long edges (PHOTO 10.12.), a box between two cylinders. "knob"
    # carries the whole bar's size (the grip's checks); it is the box, the cylinders round it
    black = [0.03, 0.03, 0.035, 1]
    knob.add_geom(name="knob", type=box, size=[(pw - pd) / 2, pl / 2, pd / 2],
                  pos=[0, 0, back + pd / 2], rgba=black, mass=0.05)  # fmt: skip
    for side, name in ((1, "knob_edge_a"), (-1, "knob_edge_b")):
        knob.add_geom(name=name, type=cyl, size=[pd / 2, pl / 2, 0], rgba=black, mass=0.005,
                      pos=[side * (pw - pd) / 2, 0, back + pd / 2],
                      quat=[np.sqrt(0.5), np.sqrt(0.5), 0, 0])  # fmt: skip
    t = THANDLE_DISC_T
    # REAL: the "disc" is the lock's silver key cylinder (14 mm seen from 30 cm), not white
    knob.add_geom(name="knob_disc", type=cyl, size=[size["disc_diameter"] / 2, t / 2, 0],
                  pos=[0, 0, back + pd + t / 2], rgba=[0.78, 0.78, 0.8, 1])  # fmt: skip


def aruco_image(dictionary: str, marker_id: int, cells: int = 6, margin: int = 1, px: int = 40):
    """The marker as printed (uint8 grey): ``cells`` black-bordered cells across, ``margin``
    white cells round it, ``px`` pixels a cell."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    img = draw(d, marker_id, cells * px)
    return cv2.copyMakeBorder(img, *[margin * px] * 4, cv2.BORDER_CONSTANT, value=255)


def _marker_material(spec, name: str, a: dict) -> str:
    """A material named ``name`` with the marker ``a`` (``aruco_image``) as its picture."""
    import tempfile

    import cv2

    img = aruco_image(a["dict"], a["id"])
    path = Path(tempfile.gettempdir()) / f"aruco_{a['dict']}_{a['id']}.png"
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path))
    mat = spec.add_material(name=name, rgba=[1, 1, 1, 1])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name


def _aruco(spec, door, a: dict, hs) -> None:
    """The marker (``aruco_image``) on the door's lock-side edge, ``a["below"]`` under the knob's
    axis, flat on the edge: a thin box with the picture on its face (``build``'s ``aruco``)."""
    _marker_material(spec, "aruco", a)
    half = a["side"] * 8 / 6 / 2  # the white margin round the black square
    t = 0.0005
    door.add_geom(name="aruco", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, t / 2],
                  pos=THANDLE_AXIS + THANDLE_ROT @ [0.0, -a["below"], t / 2] - hs,
                  quat=quat(THANDLE_ROT), material="aruco", contype=0, conaffinity=0)  # fmt: skip


def _turn(axis, deg: float) -> np.ndarray:
    r = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), np.radians(deg))
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def door_frame(deg: float, cabinet: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The door ``deg`` open: (rotation, hinge point), world, the cabinet moved by ``cabinet``
    (``cabinet_offset``; ``None``: where the CAD has it). Its x runs from the hinge to the knob,
    y up, z out of its front; its inner face is the plane z = 0, its lower edge y = 0.235."""
    r_m, p_m = asm_to_world(R_ASM_MACHINE, MACHINE_IN_ASM)
    if cabinet is not None:
        r_m, p_m = cabinet[:3, :3] @ r_m, cabinet[:3, :3] @ p_m + cabinet[:3, 3]
    return r_m @ _turn([0, -1, 0], deg), p_m + r_m @ HINGE / 1000


def base_latch_frame() -> np.ndarray:
    """Where the latch is mounted: 4x4 world <- latch frame (the CAD's, see ``BASE_LATCH_DIR``:
    y up, z out of the door's inner face where it catches it). Placed by the door (the cabinet
    at ``BASE_LATCH_CABINET``) caught at ``BASE_LATCH_DOOR_DEG``: the block's back on its inner
    face ``BASE_LATCH_ALONG`` from the hinge, its top ``BASE_LATCH_OVERLAP`` above the door's
    lower edge."""
    r, hinge = door_frame(BASE_LATCH_DOOR_DEG, cabinet_offset(*BASE_LATCH_CABINET))
    along, inward = r[:, 0].copy(), -r[:, 2]  # inward: out of the inner face, to the latch
    along[2] = inward[2] = 0.0
    z, y = inward / np.linalg.norm(inward), np.array([0.0, 0.0, 1.0])
    t = np.eye(4)
    t[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    face = hinge + BASE_LATCH_ALONG * along / np.linalg.norm(along)
    t[:3, 3] = face + (BASE_LATCH_GAP - BASE_LATCH_BACK) * z
    bottom = (hinge + r @ [0.0, 0.235, 0.0])[2]
    t[2, 3] = bottom + BASE_LATCH_OVERLAP - BASE_LATCH_TOP
    return t


def _base_latch(spec, world) -> None:
    """The latch (``base_latch_frame``) and the profile that holds it from the table: the plate
    fixed; the body "latch" (the bracket) turns on the bolt (joint "latch_yaw"); in it the body
    "latch_block" goes down ("latch_push"), with the marker ``BASE_LATCH_ARUCO`` on its angled
    face (geom "latch_aruco") and the magnet on its back (site "latch_magnet")."""
    t = base_latch_frame()
    r = t[:3, :3]
    mesh = mujoco.mjtGeom.mjGEOM_MESH
    for name in ("latch_plate", "latch_bracket", "latch_block"):
        spec.add_mesh(name=name, file=str(BASE_LATCH_DIR / f"{name}.stl"), scale=[0.001] * 3)
    world.add_geom(name="latch_plate", type=mesh, meshname="latch_plate", pos=t[:3, 3],
                   quat=quat(r), rgba=GREY)  # fmt: skip
    # the profile behind the plate, along the door (the latch's x), to the table's edge
    p = BASE_LATCH_PROFILE
    behind = t[:3, 3] + r @ [0.0, 0.0, -0.010 - p / 2]
    d = r[:, 0] if r[1, 0] > 0 else -r[:, 0]  # towards the robot's table
    edge = -(TABLE_D / 2 - BASE_TO_EDGE) / 1000
    length = max((edge - behind[1]) / d[1], 0.0) + 0.05
    world.add_geom(name="latch_profile", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[length / 2 + 0.05, p / 2, p / 2],
                   pos=behind + (length / 2 - 0.05) * d, quat=quat(r), rgba=STEEL)  # fmt: skip
    bx, bz = BASE_LATCH_BOLT
    bolt = np.array([bx, 0.0, bz])
    bracket = world.add_body(name="latch", pos=t[:3, 3] + r @ bolt, quat=quat(r))
    bracket.add_joint(name="latch_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                      range=BASE_LATCH_YAW_RANGE, limited=True, stiffness=BASE_LATCH_YAW_SPRING,
                      damping=0.05, armature=1e-3)  # fmt: skip
    bracket.add_geom(name="latch_bracket", type=mesh, meshname="latch_bracket", pos=-bolt,
                     rgba=[0.2, 0.4, 0.75, 1], mass=0.15)  # fmt: skip
    block = bracket.add_body(name="latch_block")
    block.add_joint(name="latch_push", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0],
                    range=BASE_LATCH_PUSH_RANGE, limited=True, stiffness=BASE_LATCH_PUSH_SPRING,
                    springref=-0.01, damping=1.0, armature=0.01)  # fmt: skip
    block.add_geom(name="latch_block", type=mesh, meshname="latch_block", pos=-bolt,
                   rgba=[0.85, 0.5, 0.2, 1], mass=0.1)  # fmt: skip
    a = BASE_LATCH_ARUCO
    half, th = a["side"] * 8 / 6 / 2, 0.0005
    at, n = BASE_LATCH_FACE
    slope = np.cross(n, [-1.0, 0, 0])  # up the face
    rm = np.column_stack([np.cross(slope, n), slope, n])
    block.add_geom(name="latch_aruco", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, th / 2],
                   pos=at + th / 2 * n - bolt, quat=quat(rm),
                   material=_marker_material(spec, "latch_aruco", a), contype=0,
                   conaffinity=0)  # fmt: skip
    block.add_site(name="latch_magnet",
                   pos=np.array([0.0, BASE_LATCH_TOP - BASE_LATCH_OVERLAP / 2, BASE_LATCH_BACK])
                   - bolt, size=[0.004, 0, 0], rgba=[0.8, 0.1, 0.1, 1])  # fmt: skip
    for body in ("latch", "latch_block"):  # the plate's and the profile's hulls hold them
        spec.add_exclude(bodyname1="world", bodyname2=body)


class BaseLatch:
    """
    The latch on the table (``build``'s base_latch): its magnet pulls the door's inner face
    with ``BASE_LATCH_MAGNET`` while the block is up and its back within
    ``BASE_LATCH_MAGNET_REACH`` of the face (an equal pull on the block). ``caught``: the door
    has been on it. Call ``step`` after every physics step.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.door = model.body("door").id
        self.block = model.body("latch_block").id
        self.site = model.site("latch_magnet").id
        self.q_push = int(model.joint("latch_push").qposadr[0])
        self.q_yaw = int(model.joint("latch_yaw").qposadr[0])
        self.caught = False
        self.pulling = False
        self.deepest = 0.0  # m: the furthest the door pushed the block down

    def gap(self, data) -> float:
        """m: the magnet off the door's inner face (< 0: on the door's other side)."""
        door = data.body(self.door)
        return float(-(data.site_xpos[self.site] - door.xpos) @ door.xmat.reshape(3, 3)[:, 2])

    def step(self, data) -> None:
        data.xfrc_applied[[self.door, self.block]] = 0.0
        push = float(data.qpos[self.q_push])
        self.deepest = max(self.deepest, push)
        door = data.body(self.door)
        r = door.xmat.reshape(3, 3)
        p = data.site_xpos[self.site]
        across = float((p - door.xpos) @ r[:, 0])  # along the door from its hinge
        gap = self.gap(data)
        self.pulling = (push < 0.003 and -0.003 < gap < BASE_LATCH_MAGNET_REACH
                        and 0.0 < across < 0.605)  # fmt: skip
        if not self.pulling:
            return
        if gap < 0.002:
            self.caught = True
        f = BASE_LATCH_MAGNET * -r[:, 2]  # the door to the latch: out of its inner face
        for body, force in ((self.door, f), (self.block, -f)):
            data.xfrc_applied[body, :3] = force
            data.xfrc_applied[body, 3:] = np.cross(p - data.xipos[body], force)

    def state(self, data) -> dict:
        return {
            "pushed_mm": round(1000 * float(data.qpos[self.q_push]), 1),
            "pushed_most_mm": round(1000 * self.deepest, 1),
            "yaw_deg": round(float(np.degrees(data.qpos[self.q_yaw])), 2),
            "gap_mm": round(1000 * self.gap(data), 1),
            "magnet": bool(self.pulling),
            "caught": self.caught,
        }


def _twofg(tool0, start: float = 0.0) -> None:
    """The 2FG7 on the flange (``TWOFG_*``): its body (from ``start``, m from the flange: what's
    under it, the quick changer) and two fingers, which ``set_fingers`` moves; the site "tcp"
    between the finger pads."""
    box = mujoco.mjtGeom.mjGEOM_BOX
    bx, by, bz = TWOFG_BODY
    tool0.add_geom(name="twofg_body", type=box, size=[bx / 2, by / 2, (bz - start) / 2],
                   pos=[0, 0, (bz + start) / 2],
                   rgba=[0.25, 0.27, 0.3, 1], mass=TWOFG_MASS)  # fmt: skip
    fx, fy, fz = TWOFG_FINGER
    for name, side in (("finger_a", 1), ("finger_b", -1)):
        tool0.add_geom(name=name, type=box, size=[fx / 2, fy / 2, fz / 2],
                       pos=[side * (TWOFG_OPEN + fx) / 2, 0, bz + fz / 2],
                       rgba=[0.8, 0.8, 0.82, 1], mass=0.0)  # fmt: skip
    tool0.add_site(name="tcp", pos=[0, 0, TWOFG_TCP], size=[0.004, 0, 0], rgba=[1, 0, 0, 1])


def set_fingers(model, width_m: float) -> None:
    """The 2FG7's fingers ``width_m`` apart (between their inner faces); no-op without them."""
    try:
        a, b = model.geom("finger_a").id, model.geom("finger_b").id
    except KeyError:
        return
    half = (max(width_m, 0.0) + TWOFG_FINGER[0]) / 2
    model.geom_pos[a, 0], model.geom_pos[b, 0] = half, -half


def has(model, kind: str, name: str) -> bool:
    """Whether ``model`` has the named ``kind`` ("geom", "body", "equality", ...)."""
    try:
        getattr(model, kind)(name)
    except KeyError:
        return False
    return True


def _door_and_knob():
    """The door's CAD split into the panel and the knob's rocker plate (mm, door part frame)."""
    import trimesh

    mesh = trimesh.load(CAD / "di.monta_02-010_machine_door.stl")
    on_plate = (mesh.vertices[mesh.faces][:, :, 0] > -HINGE[0] + 0.1).any(axis=1)  # and stem
    out = []
    for keep, origin in ((~on_plate, HINGE * 0), (on_plate, KNOB_PIVOT)):
        faces = mesh.faces[keep]
        used, faces = np.unique(faces, return_inverse=True)
        out.append((mesh.vertices[used] - origin, faces.reshape(-1, 3)))
    return out


class Latch:
    """
    The door's lock, an equality that holds the door shut. Turning the knob past
    ``KNOB_UNLOCK`` releases it, and the latch's spring pushes the door open to about
    ``DOOR_POP``; once the door has been opened and is shut again, it locks (the spring is
    pressed in again on the way). The T-handle pushed in past ``KNOB_KEYED``: ``keyed``, the door
    locks once shut (at once, if it is) and turning no longer opens it. Call ``step`` after every
    physics step.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.door_joint = model.joint("door").id
        self.eq = model.equality("door_lock").id
        self.door = int(model.joint("door").qposadr[0])
        self.knob = int(model.joint("knob").qposadr[0])
        self.unlock = THANDLE_UNLOCK if has(model, "geom", "knob_disc") else KNOB_UNLOCK
        self.knob_in = self.knob_dof = None
        if has(model, "joint", "knob_in"):
            self.knob_in = int(model.joint("knob_in").qposadr[0])
            self.knob_dof = int(model.joint("knob_in").dofadr[0])
        self.opened = self.keyed = False
        self.deepest = 0.0  # m, the furthest the knob has been pushed in
        self.anchor = 0.0  # m: where the knob's friction holds it (stick-slip)

    def pushed_in(self, data) -> float:
        """How far the knob is pushed into the door (m; 0 without the T-handle)."""
        return 0.0 if self.knob_in is None else float(data.qpos[self.knob_in])

    def locked(self, data) -> bool:
        return bool(data.eq_active[self.eq])

    def _friction(self, data) -> None:
        """The knob's axial friction, stick-slip: a stiff spring to ``anchor`` up to
        ``KNOB_PUSH``; beyond, the anchor moves with the knob (it slides)."""
        q = float(data.qpos[self.knob_in])
        f = -KNOB_STICK * (q - self.anchor)
        if abs(f) > KNOB_PUSH:
            f = float(np.sign(f)) * KNOB_PUSH
            self.anchor = q + f / KNOB_STICK
        data.qfrc_applied[self.knob_dof] = f

    def step(self, data) -> None:
        if self.knob_in is not None:
            self._friction(data)
        self.deepest = max(self.deepest, self.pushed_in(data))
        if self.deepest > KNOB_KEYED:
            self.keyed = True
        if self.keyed:
            if data.qpos[self.door] < np.radians(0.5):
                data.eq_active[self.eq] = 1
        elif data.eq_active[self.eq]:
            if data.qpos[self.knob] / self.unlock >= 1.0:  # turned far enough its way
                data.eq_active[self.eq], self.opened = 0, False
        elif data.qpos[self.door] > np.radians(3):
            self.opened = True
        elif self.opened and data.qpos[self.door] < np.radians(0.5):
            data.eq_active[self.eq] = 1
        pressed = data.qpos[self.door] < DOOR_POP  # the spring only reaches this far
        self.model.jnt_stiffness[self.door_joint] = POP_SPRING if pressed else 0.0


def suction(model, data, on: bool) -> bool:
    """
    The vacuum: on, it grips the door if the cup is within ``SUCTION_REACH`` of it (a ball joint
    at the cup's tip); off, it lets go. Returns whether the door is gripped.
    """
    eq = model.equality("suction").id
    if not on:
        data.eq_active[eq] = 0
        return False
    if data.eq_active[eq]:
        return True
    tip, axis = data.site("tcp").xpos, data.site("tcp").xmat.reshape(3, 3)[:, 2]
    back = CUP_L  # from the cup's base: a cup pressed onto the door (a few mm in) grips too
    geom = np.zeros(1, np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # the cell's CAD, not the arm's meshes
    cup = model.body("tool0").id
    dist = mujoco.mj_ray(model, data, tip - back * axis, axis, groups, 1, cup, geom)
    if not 0 <= dist <= SUCTION_REACH + back or model.geom_bodyid[geom[0]] != model.body("door").id:
        return False
    door = data.body("door")
    model.eq_data[eq, :3] = [0, 0, TCP_Z]  # on tool0
    model.eq_data[eq, 3:6] = door.xmat.reshape(3, 3).T @ (tip - door.xpos)  # on the door
    data.eq_active[eq] = 1
    return True


HOME = [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]  # = SimHardware's HOME
ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def arm_qpos_index(model) -> list[int]:
    return [int(model.joint(n).qposadr[0]) for n in ARM_JOINTS]
