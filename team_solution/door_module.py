"""
What is on the door's inner side, in the door frame (``DoorCell``'s, as ``mujoco_cell.world``'s:
x from the hinge edge towards the knob, y up from the floor, z out of the door's front; the
inner face is z = 0, so "into the cabinet" is -z): the sensor module, its tube and holder, the
stud and its nut. Pure numpy: the ROS container and the sim (``mujoco_cell.team_parts``) share it.

The numbers are the team cell model's (``team_green_mujoco_sim``, ``cell_model.py``, 14.12.):
TAPE (tape measure), PHOTO, GUESS. That model's door frame (x into the cabinet, y = -from the
hinge, z up) is ours as (-y, z, -x).
"""

from __future__ import annotations

import numpy as np

DOOR_Z = 0.235  # TAPE: the door's lower edge above the floor
# the module: heights above the door's lower edge, ``from hinge`` across the door
MODULE_SIZE = (0.437, 0.595, 0.0836)  # TAPE: width, height; depth as scanned
MODULE_FROM_HINGE = 0.250  # TAPE: its middle
MODULE_BOTTOM = 1.03  # TAPE
MODULE_TILT = 4.0  # deg, TAPE/team: its top out from the plate, about its bottom edge
MODULE_MASS = 7.5  # kg, team 11.12.
MODULE_COM_DOWN = 0.03  # GUESS: its centre of mass below the tube's centre (it hangs plumb)
MODULE_REMOVE_SWING = 22.5  # deg, team 14.12.: its bottom out about its top hinge, then lifted off
HOLE_DOWN = 0.0115  # its hole's centre below the tube's (the scan against the photo)
STUD_FROM_HINGE, STUD_H = 0.155, 1.055  # TAPE 11.12.
STUD_TIP, NUT_SEAT = 0.060, 0.052  # TAPE 7.12.: out of the inner plate
NUT_FLATS, NUT_HEIGHT = 0.010, 0.005  # M6
NUT_PITCH, NUT_TURNS = 0.001, 8  # M6: 8 turns from its seat off the stud's tip (8 mm)
TUBE_FROM_HINGE, TUBE_H = 0.250, 1.26  # PHOTO: the module's ring hangs on it
TUBE_R, TUBE_LENGTH = 0.0755, 0.10  # PHOTO


def ours(p) -> np.ndarray:
    """cell_model's door frame -> ours, (n, 3)."""
    p = np.asarray(p, float).reshape(-1, 3)
    return np.column_stack([-p[:, 1], p[:, 2], -p[:, 0]])


def point(from_hinge: float, height: float, depth: float = 0.0) -> np.ndarray:
    """cell_model's door frame: ``depth`` into the cabinet, ``height`` above the lower edge."""
    return np.array([depth, -from_hinge, DOOR_Z + height])


def hang(p, tilt_deg: float = MODULE_TILT) -> np.ndarray:
    """The upright module's points (cell_model's frame) leant ``tilt_deg`` top out about its
    bottom edge on the plate."""
    a = np.radians(tilt_deg)
    rel = np.asarray(p, float) - [0, 0, DOOR_Z + MODULE_BOTTOM]
    x = rel[..., 0] * np.cos(a) + rel[..., 2] * np.sin(a)
    z = -rel[..., 0] * np.sin(a) + rel[..., 2] * np.cos(a)
    return np.stack([x, rel[..., 1], z + DOOR_Z + MODULE_BOTTOM], axis=-1)


def _one(p) -> np.ndarray:
    return ours(p)[0]


def stud() -> np.ndarray:
    """The stud's foot on the inner face (door frame); it runs along -z."""
    return _one(point(STUD_FROM_HINGE, STUD_H))


def nut_seat() -> np.ndarray:
    """The nut's outer face, seated (door frame)."""
    return _one(point(STUD_FROM_HINGE, STUD_H, NUT_SEAT + NUT_HEIGHT))


def hole_centre() -> np.ndarray:
    """The module's hole centre on its back face (the plate's side), as it hangs (door frame)."""
    return _one(hang(point(TUBE_FROM_HINGE, TUBE_H - HOLE_DOWN)))


def hole_axis() -> np.ndarray:
    """The hole's axis, out of the module (away from the plate), as it hangs (door frame)."""
    a = hang(point(TUBE_FROM_HINGE, TUBE_H - HOLE_DOWN, 1.0))
    v = _one(a) - hole_centre()
    return v / np.linalg.norm(v)


def top_hinge() -> np.ndarray:
    """The middle of the module's top back edge, the hinge it swings out about (door frame); the
    hinge's axis is the door frame's x (the bottom goes out turning about +x)."""
    return _one(hang(point(MODULE_FROM_HINGE, MODULE_BOTTOM + MODULE_SIZE[1])))


def module_com() -> np.ndarray:
    """The module's centre of mass (door frame)."""
    return _one(hang(point(TUBE_FROM_HINGE, TUBE_H - MODULE_COM_DOWN, MODULE_SIZE[2] / 2)))


def turn_about(axis, angle_rad: float) -> np.ndarray:
    """Rotation matrix: ``angle_rad`` about the unit ``axis`` (right hand)."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle_rad) * kx + (1 - np.cos(angle_rad)) * kx @ kx


def nut_inner() -> np.ndarray:
    """The nut's face on its seat (door frame): where the screw remover's socket tip goes."""
    return _one(point(STUD_FROM_HINGE, STUD_H, NUT_SEAT))


# --- the tools on the robot's table (cell_model; base frame, m); the table's top: z = TABLE_TOP
TABLE_TOP = -0.015  # the robot's base plate (mujoco_cell.world.BASE_PLATE) above the table
# the printed screw remover (team photos 14.12., scaled by its M3 nuts): a body, on it a T (a stem
# and a bar across its top); the black hex socket sticks out of the bar's front face. The 2FG7
# closes on the stem from behind. Its frame: x along its front, y back from the front face, z up,
# origin at the body's bottom front left. It turns the nut itself (a motor inside: GUESS)
SR_BODY = (0.124, 0.050, 0.100)  # PHOTO: x, y, z
SR_BAR = (0.023, 0.095, 0.033)  # PHOTO: the T's bar: x from, x to, height
SR_STEM = (0.036, 0.035)  # GUESS width (under the 2FG7's 37.1 open), PHOTO height
SR_SOCKET = (0.036, 0.0165, 0.010, 0.035)  # x from the bar's start, radius, down from the top,
# out of the front (GUESS: it must stick out ~32 mm or more to reach the nut in its recess)
SR_STAND = (-0.40, 0.05, 180.0)  # GUESS: base x, y, turned (deg): the nut's side of the door
SR_RATE = 2.0  # GUESS: turns/s the socket undoes the nut at, once on it
# the module fork (01-007 tool_SA): a ring that clips round the 2FG7, two arms with hooks
FORK_BACK = 0.06  # GUESS: flange -> the ring's back face
FORK_HOOK = 0.182  # CAD: the ring's back face -> the hooks' bulge
FORK_TIPS = FORK_BACK + 0.192  # CAD: flange -> the arms' tips
FORK_STAND = (0.40, 0.25)  # GUESS: base x, y; it stands on its arm tips, ring up
HOOK_DEPTH = 0.045  # the hooks this far out of the plate: behind the hole's lip, in its undercut
BENCH = (-0.10, 0.36)  # GUESS: where the module is laid on the table (its hole's centre, base)


def sr_stand() -> np.ndarray:
    """4x4: the screw remover's frame where it waits on the table."""
    a = np.radians(SR_STAND[2])
    t = np.eye(4)
    t[:3, :3] = turn_about([0, 0, 1], a)
    t[:3, 3] = [SR_STAND[0], SR_STAND[1], TABLE_TOP + 0.001]
    t[:3, 3] -= t[:3, :3] @ [SR_BODY[0] / 2, SR_BODY[1] / 2, 0]
    return t


def sr_grip() -> np.ndarray:
    """Where the fingertips go on the screw remover: the stem's middle, 20 mm in from its back."""
    x0, x1, _ = SR_BAR
    return np.array([(x0 + x1) / 2, SR_BODY[1] - 0.020, SR_BODY[2] + SR_STEM[1] / 2])


def sr_socket() -> np.ndarray:
    """The socket's tip (the screw remover's frame); the socket points along -y."""
    x0, _, bar = SR_BAR
    sx, sz, _, out = SR_SOCKET
    return np.array([x0 + sx, -out, SR_BODY[2] + SR_STEM[1] + bar - sz])


def fork_stand() -> np.ndarray:
    """4x4: the spare fork where it waits on the table, its frame the flange's when mounted (z,
    the tool's axis, down: it stands on its arm tips)."""
    t = np.eye(4)
    t[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t[:3, 3] = [FORK_STAND[0], FORK_STAND[1], TABLE_TOP + FORK_TIPS + 0.001]
    return t
