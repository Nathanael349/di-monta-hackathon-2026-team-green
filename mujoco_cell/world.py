"""
The cell in MuJoCo: the UR20 on its table, the Schmalz suction gripper and the D455 on the wrist,
and the cabinet with its door. Desk only.

World frame = the robot controller's *Base* frame (m), the frame of ``hw.tcp_posture()``.
Every value says where it comes from: TAPE (our tape measure), PHOTO, SHEET (datasheet),
CALIB (our camera calibration, slot 8.12.) or GUESS (measure it).
Not modelled: the cabinet's 4 deg lean, the door lock, cables.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARM_XML = ROOT / "data/ur20_mujoco/ur20.xml"  # `make mujoco-model`
HAND_EYE = ROOT / "data/hand_eye.json"  # `make calib`, if present it replaces T_FLANGE_CAM

# --- table and robot
TABLE_W, TABLE_D, TABLE_H = 0.96, 0.51, 0.68  # TAPE
BASE_TO_EDGE = 0.125  # PHOTO: base axis -> table edge facing the machine
BASE_PLATE = 0.015  # GUESS: mounting plate under the base
FLOOR = -(TABLE_H + BASE_PLATE)

# --- machine: the cabinet stands in -y, its door faces the robot
TABLE_TO_DOOR = 1.16  # TAPE: table edge -> front of the closed door
HINGE_X = 0.17  # PHOTO, +-4 cm: hinge edge (left, seen from the robot)
DOOR_W, DOOR_H, DOOR_Z = 0.605, 1.68, 0.235  # TAPE: width, height, bottom above the floor
DOOR_T = 0.065  # TAPE: door depth
DOOR_MASS = 25.0  # GUESS
HANDLE_Z, HANDLE_H = 0.97, 0.08  # TAPE: handle from 97 cm above the door's bottom, 8 cm long
HANDLE_REACH = 0.03  # GUESS: how far it stands off the door
CABINET_DEPTH = 0.60  # GUESS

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
T_FLANGE_CAM = np.array(  # CALIB: hand-eye, OpenCV camera frame (x right, y down, z forward)
    [
        [-0.01723, -0.98798, -0.15360, -0.07633],
        [0.99983, -0.01593, -0.00969, 0.01200],
        [0.00712, -0.15374, 0.98809, 0.01215],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
CAMERA_BOX = (0.124, 0.029, 0.026)  # SHEET: width, height, depth (x, y, z of the camera frame)
DEPTH_RANGE = (0.4, 6.0)  # SHEET: the D455 reads no depth outside this (m)

GREY, STEEL = [0.55, 0.55, 0.55, 1], [0.7, 0.72, 0.75, 1]
DARK, WALL = [0.15, 0.16, 0.19, 1], [0.35, 0.36, 0.4, 1]


def hand_eye() -> np.ndarray:
    """``T_flange_cam``: ``data/hand_eye.json`` if it exists, else the calibration above."""
    if HAND_EYE.exists():
        return np.array(json.loads(HAND_EYE.read_text())["extrinsics"], float)
    return T_FLANGE_CAM.copy()


def mujoco_camera_quat(r_cv: np.ndarray) -> np.ndarray:
    """MuJoCo cameras look along -z with y up: the OpenCV frame turned 180 deg about x."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (r_cv @ np.diag([1.0, -1.0, -1.0])).ravel())
    return quat


def build(door_deg: float = 0.0, t_flange_cam: np.ndarray | None = None, markers=()):
    """
    Compiled ``(model, data)`` with the arm at home and the door at ``door_deg``.
    ``markers``: world points to show as small red spheres (checks, debugging).
    """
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
        for geom in body.geoms:
            geom.rgba = [0.75, 0.77, 0.8, 1]
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER

    def slab(body, name, lo, hi, rgba, **more):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return body.add_geom(
            name=name, type=box, size=(hi - lo) / 2, pos=(hi + lo) / 2, rgba=rgba, **more
        )

    world = spec.worldbody
    world.add_light(pos=[0, -0.5, 2.0], dir=[0, -0.3, -1])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1],
                   pos=[0, 0, FLOOR], rgba=GREY)  # fmt: skip

    # table: the base in the middle of the long side, BASE_TO_EDGE from the machine-side edge
    top, half, leg = -BASE_PLATE, TABLE_W / 2, 0.045
    front, back = -BASE_TO_EDGE, TABLE_D - BASE_TO_EDGE
    slab(world, "table_top", (-half, front, top - leg), (half, back, top), STEEL)
    for i, (x, y) in enumerate([(x, y) for x in (-half, half - leg) for y in (front, back - leg)]):
        slab(world, f"table_leg{i}", (x, y, FLOOR), (x + leg, y + leg, top - leg), STEEL)
    slab(world, "base_plate", (-0.1, -0.1, top), (0.1, 0.1, 0), STEEL)

    # cabinet: walls around the door opening, open at the front
    y_door = -(BASE_TO_EDGE + TABLE_TO_DOOR)  # front face of the closed door
    y_in, y_back = y_door - DOOR_T, y_door - DOOR_T - CABINET_DEPTH
    x_lock, z0, z1 = HINGE_X - DOOR_W, FLOOR + DOOR_Z, FLOOR + DOOR_Z + DOOR_H
    for name, lo, hi in (
        ("cab_hinge_side", (HINGE_X, y_back, FLOOR), (HINGE_X + 0.02, y_in, z1 + 0.02)),
        ("cab_lock_side", (x_lock - 0.02, y_back, FLOOR), (x_lock, y_in, z1 + 0.02)),
        ("cab_back", (x_lock - 0.02, y_back - 0.02, FLOOR), (HINGE_X + 0.02, y_back, z1 + 0.02)),
        ("cab_roof", (x_lock, y_back, z1), (HINGE_X, y_in, z1 + 0.02)),
        ("cab_plinth", (x_lock, y_back, FLOOR), (HINGE_X, y_in, z0)),
    ):
        slab(world, name, lo, hi, WALL)

    # door: hinged at its front hinge edge, opens towards the robot (0 = shut)
    door = world.add_body(name="door", pos=[HINGE_X, y_door, 0])
    door.add_joint(name="door", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, -1],
                   range=np.radians([0, 120]), limited=True, damping=5.0)  # fmt: skip
    slab(door, "door_panel", (-DOOR_W, -DOOR_T, z0), (0, 0, z1), DARK, mass=DOOR_MASS)
    hz = z0 + HANDLE_Z
    lo, hi = (-DOOR_W + 0.015, 0, hz), (-DOOR_W + 0.04, HANDLE_REACH, hz + HANDLE_H)
    slab(door, "door_handle", lo, hi, STEEL, mass=0.1)

    tool0 = spec.body("tool0")
    # Schmalz ECBPi with its suction cup, along the flange's z axis
    z = FLANGE_PLATE + ECBPI_L / 2
    tool0.add_geom(name="flange_plate", type=cyl, size=[0.035, FLANGE_PLATE / 2, 0],
                   pos=[0, 0, FLANGE_PLATE / 2], rgba=STEEL, mass=0.1)  # fmt: skip
    tool0.add_geom(name="ecbpi", type=cyl, size=[ECBPI_D / 2, ECBPI_L / 2, 0], pos=[0, 0, z],
                   rgba=[0.2, 0.45, 0.75, 1], mass=ECBPI_MASS)  # fmt: skip
    tool0.add_geom(name="cup", type=cyl, size=[CUP_D / 2, CUP_L / 2, 0],
                   pos=[0, 0, TCP_Z - CUP_L / 2], rgba=[0.1, 0.1, 0.1, 1], mass=0.02)  # fmt: skip
    tool0.add_site(name="tcp", pos=[0, 0, TCP_Z], size=[0.004, 0, 0], rgba=[1, 0, 0, 1])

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
    data = mujoco.MjData(model)
    data.qpos[arm_qpos_index(model)] = HOME
    data.qpos[model.joint("door").qposadr[0]] = np.radians(door_deg)
    mujoco.mj_forward(model, data)
    return model, data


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
