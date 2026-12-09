"""
Open the cabinet by its T-handle lock with the OnRobot 2FG7: see the knob, grip it on its axis,
turn it, and pull the door open by it in one grip.

The lock is a black paddle that turns about a key cylinder at its lower end; the cylinder's face is
a white disc, and its axis is square to the door. One image gives only the direction to the disc;
the door's plane, from the CAD, gives the distance: the disc's centre is where the camera's ray
through its pixel meets the plane of the disc's face ("Plane-Constrained Monocular Grasping of a
T-Handle Cabinet Lock"). The plane's normal is the knob's axis; the paddle's direction in the image
gives how the fingers turn. No depth: the D455 reads none this close.

1. **far look**: the camera 45 cm in front of where the CAD has the knob: the disc, the paddle
2. **near look**: 22 cm in front of what the far look found: the same, again (they must agree)
3. **grip**: the fingers on the paddle's ends (the cell's 2FG7 has its fingers mounted outwards,
   33-71 mm: it can't close across the 16 mm paddle, so it grips its 55 mm length), the gripper's
   axis square to the door; in straight along the axis, close, check the width
4. **turn** the knob ``TURN`` about its axis (the gripper orbits it: it holds the paddle's middle,
   the axis is at the paddle's end): the latch releases
5. **open**: pull the door round its hinge to ``MAX_OPEN``, holding the knob all the way: it lets
   go only there, then backs off straight out and goes home

The free moves (home, to the looks, to the grip, home again) are planned by ``planner`` (MoveIt:
``team_green_ros``'s ``knob_task``) around the cell; without one they are joint moves. The moves
in contact are straight lines and arcs, solved here and checked for collisions by
``mujoco_cell.knob_plan``.

    python -m team_solution.knob --url http://localhost:8081      the MuJoCo cell (make mujoco-knob)
    python -m team_solution.knob --url http://localhost:8080      the robot: YOUR SLOT ONLY

It talks to the hardware server only through ``HardwareClient``: the simulation and the robot get
the same commands.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass

import numpy as np

from team_solution import door as dt
from team_solution.door import CELL_FILE, HOME, DoorCell, DoorError, Planner, _check, _go, _solve
from team_solution.geometry import rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

# --- the lock, as the task knows it: our measurements and the CAD. The MuJoCo cell's truth is
# mujoco_cell.world.THANDLE_*; a test keeps the two the same. Door frame (m): x towards the free
# edge, y up, z out of the front
AXIS_DOOR = np.array([0.540, 1.220, 0.1132])  # GUESS: where the knob's axis meets the door
PLATE_T, GAP = 0.003, 0.008  # the lock's plate on the door; plate -> the paddle's back
PADDLE_W, PADDLE_L, PADDLE_D = 0.016, 0.055, 0.012  # MEASURED: width, length; GUESS: thickness
LOW = 0.008  # GUESS: the axis above the paddle's lower end
DISC_D = 0.0145  # MEASURED: the key cylinder's face, white
H_FACE = PLATE_T + GAP + PADDLE_D + 0.001  # the door's front -> the disc's face, along the normal
C_OFF = PADDLE_L / 2 - LOW  # the axis -> the paddle's middle, where the fingers hold it
TURN = np.radians(90.0)  # GUESS: anticlockwise seen from the front; the latch goes at about 60

# --- the 2FG7 (team_solution.sim_hw: fingers outwards, an external grip of 33-71 mm)
TCP_Z = 0.138  # flange -> the middle of the finger pads (mujoco_cell.world.TWOFG_TCP)
GRIP_MM = PADDLE_L * 1000  # the width the fingers stop at on the paddle
GRIP_TOL_MM = 1.5
GRIP_FORCE = 60  # N: GUESS, the least that turns the knob; raise it in steps on the robot
PAD_TIP = 0.006  # the TCP -> the fingertips (mujoco_cell.world: 144 mm less TWOFG_TCP)
GRIP_DEPTH = 0.007  # the fingertips this far behind the paddle's front: they hold its front 7 mm
# of 12 and stay 16 mm off the door, which they pass over as the knob turns

# --- the looks and the moves
FAR, NEAR = 0.45, 0.22  # m: camera -> the disc, along the door's normal
AGREE = 0.010  # m: the near look may move the knob this far from the far look's, no further
PRE = 0.08  # m: the paddle's front -> the fingertips, before going in
IN_STEP = 0.01  # m between waypoints of the straight moves
TURN_STEP = np.radians(5)
SWING_STEP = 2.0  # deg
CHUNK = 5  # swing waypoints a move
MAX_OPEN = 90.0  # deg: the door is pulled this far before the fingers let go
LEAVE = 0.12  # m straight out of the knob after letting go
SPEED, SLOW = 0.6, 0.12  # rad/s: free moves, moves in contact
# IK seeds, from mujoco_cell.knob_plan's search: the arm shape that keeps the most clearance
# through the grip, the turn and the whole swing
GRIP_SEED = [0.88, -1.21, 1.69, -0.48, 0.88, 1.57]
ROLL = 1.0  # +1: the fingers close along the paddle pointing up (its far end); -1: down
# --- perception
SCALE_TOL = 0.15  # the disc's size may be this far off what its distance predicts
MAX_VIEW = np.radians(35)  # the ray and the door's normal; more: a pixel moves the point a lot
UP_TOL = np.radians(15)  # the paddle this far off upright: it's turned, or wrongly found
ROI = 0.06  # m round where the disc is expected, searched in the image


# ---------------------------------------------------------------- geometry


def door_plane(cell: DoorCell, deg: float = 0.0) -> tuple[np.ndarray, float, np.ndarray]:
    """The door's front at the lock: unit normal ``n`` (out, towards the robot), ``d`` (``n.P = d``
    for its points), and its up ``g`` (base frame)."""
    _, r = cell.door_frame(deg)
    n = r[:, 2]
    return n, float(n @ cell.door_point(AXIS_DOOR, deg)), r[:, 1]


def nominal_disc(cell: DoorCell) -> np.ndarray:
    """Where the CAD has the disc's centre (base frame)."""
    return cell.door_point(AXIS_DOOR + [0.0, 0.0, H_FACE])


def frame_of(x, z, p) -> np.ndarray:
    """4x4 with axes ``x`` (made square to ``z``), ``z`` and origin ``p``."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float) - np.dot(x, z) * z
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = p
    return t


def look_pose(target, n, up, dist: float, t_flange_cam) -> np.ndarray:
    """Flange pose (4x4) that puts the camera ``dist`` in front of ``target`` along ``n``,
    looking at it (its optical axis along ``-n``), the image upright (``up``)."""
    t_cam = frame_of(np.cross(-np.asarray(up), -np.asarray(n)), -np.asarray(n),
                     np.asarray(target) + dist * np.asarray(n))  # fmt: skip
    # OpenCV: x right, y down, z forward; x = y cross z with y = -up
    return t_cam @ np.linalg.inv(t_flange_cam)


def tool_pose(tcp, n, a) -> np.ndarray:
    """Flange pose (4x4) for the 2FG7's TCP at ``tcp``, its axis into the door (``-n``), the
    fingers closing along ``a`` (in the door's plane)."""
    t = frame_of(a, -np.asarray(n), tcp)
    t[:3, 3] -= TCP_Z * t[:3, 2]
    return t


def grip_point(disc, n, a) -> np.ndarray:
    """The TCP on the paddle: its middle along it, the fingertips ``GRIP_DEPTH`` in."""
    depth = 0.001 + GRIP_DEPTH - PAD_TIP  # the disc's face is 1 mm proud of the paddle
    return np.asarray(disc) + C_OFF * np.asarray(a) - depth * np.asarray(n)


def about(axis_point, axis, angle: float) -> np.ndarray:
    """4x4: a turn of ``angle`` (rad) about the line through ``axis_point`` along ``axis``."""
    t = np.eye(4)
    t[:3, :3] = rotvec_to_matrix(np.asarray(axis, float) / np.linalg.norm(axis) * angle)
    t[:3, 3] = np.asarray(axis_point) - t[:3, :3] @ axis_point
    return t


def door_motion(cell: DoorCell, deg: float) -> np.ndarray:
    """4x4: how a point on the shut door moves when the door opens ``deg``."""
    p, r1 = cell.door_frame(deg)
    _, r0 = cell.door_frame(0.0)
    t = np.eye(4)
    t[:3, :3] = r1 @ r0.T
    t[:3, 3] = p - t[:3, :3] @ p
    return t


# ---------------------------------------------------------------- the planner's scene

# the 2FG7 for a planner (MoveIt), tool0 frame: mujoco_cell.world.TWOFG_*; the fingers open
TWOFG_BODY = (0.090, 0.071, 0.105)
TWOFG_FINGER = (0.008, 0.018, 0.039)
TWOFG_OPEN = 0.071
DOOR_EDGE = 0.6051  # door frame x: the CAD's rocker knob sticks out past here, our lock hasn't one


def tool_shapes(scene) -> dict:
    """The 2FG7 (body, fingers open) and the D455 (``scene.tool``'s) on tool0, for MoveIt."""
    from team_solution.scene import Box

    bx, by, bz = TWOFG_BODY
    fx, fy, fz = TWOFG_FINGER
    out = {"twofg_body": Box(np.array(TWOFG_BODY), np.array([0, 0, bz / 2]), np.eye(3))}
    for name, side in (("finger_a", 1), ("finger_b", -1)):
        pos = np.array([side * (TWOFG_OPEN + fx) / 2, 0, bz + fz / 2])
        out[name] = Box(np.array(TWOFG_FINGER), pos, np.eye(3))
    out["d455"] = scene.tool["d455"]
    return out


def lock_shapes(cell: DoorCell, cabinet=None, deg: float = 0.0) -> dict:
    """The lock on the door open ``deg`` (plate and upright paddle as one box), for MoveIt."""
    from team_solution.scene import Box

    c = cell if cabinet is None else cell.moved(np.asarray(cabinet, float))
    origin, r = c.door_frame(deg)
    size = np.array([0.050, 0.110, H_FACE])
    centre = AXIS_DOOR + [0.0, C_OFF, H_FACE / 2]
    return {"lock": Box(size, origin + r @ centre, r)}


def without_rocker(scene):
    """``scene`` (``CellScene``) with the CAD's rocker knob taken off the door: our lock is the
    T-handle on its front."""
    import dataclasses

    v, f = scene.door
    keep = ~(v[f][:, :, 0] > DOOR_EDGE).any(axis=1)
    return dataclasses.replace(scene, door=(v, f[keep]))


# ---------------------------------------------------------------- perception


def project(p, t_base_cam, k: dict) -> np.ndarray:
    """Pixel (u, v) of base-frame point ``p``."""
    c = np.linalg.inv(t_base_cam) @ np.r_[p, 1.0]
    return np.array([k["fx"] * c[0] / c[2] + k["cx"], k["fy"] * c[1] / c[2] + k["cy"]])


def ray_plane(u: float, v: float, k: dict, t_base_cam, n, d: float):
    """Where the camera's ray through pixel (u, v) meets the plane ``n.X = d``: ``(point, s, ray)``
    (base frame; ``s`` along the ray). Undistorted pixels."""
    r_c = np.array([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], 1.0])
    r = t_base_cam[:3, :3] @ (r_c / np.linalg.norm(r_c))
    o = t_base_cam[:3, 3]
    den = float(np.dot(n, r))
    if abs(den) < 1e-6:
        raise ValueError("the ray runs along the plane")
    s = (d - float(np.dot(n, o))) / den
    if s <= 0:
        raise ValueError("the plane is behind the camera")
    return o + s * r, s, r


def _gray(color: np.ndarray) -> np.ndarray:
    return np.asarray(color[..., :3], float) @ [0.299, 0.587, 0.114]


def _otsu(values: np.ndarray) -> float:
    """The level that best splits ``values`` (0-255) in two (Otsu)."""
    hist = np.bincount(np.clip(values, 0, 255).astype(int).ravel(), minlength=256).astype(float)
    p = hist / max(hist.sum(), 1.0)
    w0, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    between = (mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return float(np.argmax(between))


def _fill(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """The 4-connected part of ``mask`` that holds ``seed`` (row, col)."""
    region = np.zeros_like(mask)
    region[seed] = mask[seed]
    while True:
        grown = region.copy()
        grown[1:] |= region[:-1]
        grown[:-1] |= region[1:]
        grown[:, 1:] |= region[:, :-1]
        grown[:, :-1] |= region[:, 1:]
        grown &= mask
        if (grown == region).all():
            return region
        region = grown


def _shape(region: np.ndarray):
    """Centre (u, v), semi-axes (big, small) and the big axis's direction of a blob, from its
    moments: for a filled ellipse the variance along an axis is a quarter of its square."""
    v, u = np.nonzero(region)
    c = np.array([u.mean(), v.mean()])
    vals, vecs = np.linalg.eigh(np.cov(np.vstack([u, v])))
    return c, 2 * np.sqrt(np.maximum(vals[::-1], 0)), vecs[:, 1]


def find_disc(color: np.ndarray, uv, r_px: float, half: int) -> dict | None:
    """
    The white disc near pixel ``uv``, about ``r_px`` in radius, searched ``half`` px either side:
    a bright blob (brighter than the mid-tones: Otsu over the window), the nearest to ``uv`` of
    the right size that is round (an ellipse, if seen at an angle). Centre and radius from its
    moments, to a fraction of a pixel. ``None`` if there is none. numpy only.
    """
    h, w = color.shape[:2]
    x0, y0 = max(0, int(uv[0] - half)), max(0, int(uv[1] - half))
    x1, y1 = min(w, int(uv[0] + half)), min(h, int(uv[1] + half))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    gray = _gray(color[y0:y1, x0:x1])
    thr = _otsu(gray)
    mask = gray > max(thr, 0.5 * (thr + gray.max()))  # the disc is the brightest thing there
    for _ in range(6):  # the bright blobs nearest uv, until one fits
        vs, us = np.nonzero(mask)
        if len(us) == 0:
            return None
        i = int(np.argmin(np.hypot(us + x0 - uv[0], vs + y0 - uv[1])))
        blob = _fill(mask, (vs[i], us[i]))
        mask &= ~blob
        area = int(blob.sum())
        if not 0.3 < area / (np.pi * r_px**2) < 2.5 or area < 12:
            continue
        c, (big, small), _ = _shape(blob)
        full = area / (np.pi * big * small)  # 1: a filled ellipse
        if small / big > 0.6 and 0.8 < full < 1.2:
            r = float(np.sqrt(big * small))
            return {"u": c[0] + x0, "v": c[1] + y0, "r": r, "axes": (big, small),
                    "brightness": float(gray[blob].mean())}  # fmt: skip
    return None


def find_paddle(color: np.ndarray, disc: dict, len_px: float) -> np.ndarray | None:
    """
    The paddle's direction in the image (unit (du, dv)), from the disc towards its far end: the
    dark blob that holds the disc, its long axis (moments). ``None`` if none is found. numpy only.
    """
    h, w = color.shape[:2]
    half = int(1.3 * len_px)
    x0, y0 = max(0, int(disc["u"] - half)), max(0, int(disc["v"] - half))
    x1, y1 = min(w, int(disc["u"] + half)), min(h, int(disc["v"] + half))
    gray = _gray(color[y0:y1, x0:x1])
    cu, cv_ = disc["u"] - x0, disc["v"] - y0
    yy, xx = np.mgrid[0 : gray.shape[0], 0 : gray.shape[1]]
    dist = np.hypot(xx - cu, yy - cv_)
    # the paddle is the darkest thing round the disc: its level from a ring just outside the disc
    ring = gray[(dist > 1.3 * disc["r"]) & (dist < 1.8 * disc["r"])]
    if ring.size == 0:
        return None
    mask = (gray < np.percentile(ring, 25) + 25) | (dist < 1.2 * disc["r"] + 1)
    blob = _fill(mask, (int(round(cv_)), int(round(cu))))
    if blob.sum() > 6 * len_px**2:  # leaked into the dark door: no paddle outline
        return None
    c, (big, _), d = _shape(blob)
    if 2 * big < 0.6 * len_px:  # big: half its length / sqrt(3) * 2 for a bar; roughly
        return None
    if d @ (c - [cu, cv_]) < 0:  # from the disc towards the paddle's middle
        d = -d
    return d / np.linalg.norm(d)


@dataclass
class Look:
    disc: np.ndarray  # the disc's centre (base frame)
    along: np.ndarray  # the paddle's direction, axis -> far end, in the door's plane (base)
    distance: float  # camera -> disc along the ray (m)
    px: tuple  # (u, v, r)
    view_deg: float  # the ray against the door's normal


def look(frame: dict, cell: DoorCell, guess, t_flange_cam=None) -> Look:
    """
    The knob in one frame: the disc's pixel, its ray onto the door's plane shifted out to the disc's
    face (the CAD's ``cell``), and the paddle's direction. ``guess``: where the knob is thought to
    be (base frame): the search starts at its pixel. Raises ``DoorError`` when a check fails: no
    disc, a size that doesn't fit its distance, too slanted a view, a paddle off upright.
    """
    from team_solution.cabinet import flange_cam as hand_eye
    from team_solution.cabinet import frame_flange

    t_fc = hand_eye(frame) if t_flange_cam is None else np.asarray(t_flange_cam, float)
    t_bc = frame_flange(frame) @ t_fc
    k = frame["intrinsics"]
    n, d, up = door_plane(cell)
    d_face = d + H_FACE
    uv = project(guess, t_bc, k)
    s0 = float(np.linalg.norm(np.asarray(guess) - t_bc[:3, 3]))
    r_px = k["fx"] * DISC_D / 2 / s0
    half = int(k["fx"] * ROI / s0)
    disc = find_disc(np.asarray(frame["color"]), uv, r_px, half)
    if disc is None:
        raise DoorError(f"no white disc within {ROI * 100:g} cm of where the knob should be "
                        f"(pixel {uv.round()})")  # fmt: skip
    p, s, ray = ray_plane(disc["u"], disc["v"], k, t_bc, n, d_face)
    view = float(np.arccos(min(1.0, abs(float(np.dot(n, ray))))))
    if view > MAX_VIEW:
        raise DoorError(f"the knob is seen {np.degrees(view):.0f} deg off the door's normal")
    expect = k["fx"] * DISC_D / 2 / s
    if abs(disc["r"] / expect - 1) > SCALE_TOL:
        raise DoorError(f"the disc is {disc['r']:.1f} px across, {expect:.1f} px expected at "
                        f"{s:.3f} m: a wrong blob, plane or calibration")  # fmt: skip
    way = find_paddle(np.asarray(frame["color"]), disc, k["fx"] * PADDLE_L / s)
    if way is None:
        raise DoorError("no paddle round the disc")
    q, _, _ = ray_plane(disc["u"] + 20 * way[0], disc["v"] + 20 * way[1], k, t_bc, n, d_face)
    along = (q - p) / np.linalg.norm(q - p)
    off = float(np.arccos(np.clip(along @ up, -1, 1)))
    if off > UP_TOL:
        raise DoorError(f"the paddle is {np.degrees(off):.0f} deg off upright: turned already?")
    return Look(p, along, s, (disc["u"], disc["v"], disc["r"]), float(np.degrees(view)))


# ---------------------------------------------------------------- the plan


def _chain(poses, seed, what: str, max_step: float = 0.35) -> list[list[float]]:
    """Joints for flange poses in order, each from the one before; a jump (an arm flip) stops."""
    out, q = [], list(seed)
    for i, t in enumerate(poses):
        nxt = _solve(t, q, what)
        if out and np.abs(np.subtract(nxt, q)).max() > max_step:
            raise DoorError(f"{what}: the arm would flip at waypoint {i}")
        out.append(q := nxt)
    return out


def line(a, b, step: float = IN_STEP) -> list[np.ndarray]:
    """Flange poses on the straight line from ``a`` to ``b`` (same rotation), ``a`` excluded."""
    n = max(1, int(np.ceil(np.linalg.norm(b[:3, 3] - a[:3, 3]) / step)))
    out = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        t = b.copy()
        t[:3, 3] = (1 - s) * a[:3, 3] + s * b[:3, 3]
        out.append(t)
    return out


@dataclass
class Plan:
    """Everything after the near look, solved before the fingers touch the knob."""

    pre: list[float]  # joints: in front of the knob
    approach: list[list[float]]  # straight in to the grip
    turn: list[list[float]]  # the knob turned ``TURN``, a waypoint per ``TURN_STEP``
    swing: list[list[float]]  # the door pulled open, a waypoint per ``SWING_STEP``
    angles: list[float]  # the door's angle at each swing waypoint
    leave: list[list[float]]  # straight out of the knob after letting go
    tcp: dict  # base-frame TCP positions: "pre", "grip" (logs, the 3D view)


def plan(cell: DoorCell, disc, along, seed=None, end_deg: float = MAX_OPEN,
         roll: float = ROLL) -> Plan:  # fmt: skip
    """
    The grip, the turn, the swing and the way out, for the knob's disc at ``disc`` with the paddle
    along ``along`` (base frame; from a look), the door's hinge from ``cell``. Each move continues
    from the one before (the arm keeps its shape); ``DoorError`` where it can't.
    """
    n, _, _ = door_plane(cell)
    a = np.asarray(along, float)
    axis = np.asarray(disc) - H_FACE * n  # the knob's axis at the door's front
    grip = grip_point(disc, n, a)
    t_grip = tool_pose(grip, n, roll * a)
    t_pre = tool_pose(grip + (PRE + PADDLE_D / 2) * n, n, roll * a)
    pre = _solve(t_pre, seed or GRIP_SEED, "in front of the knob")
    approach = _chain(line(t_pre, t_grip), pre, "in to the knob")
    turns = [about(axis, n, s) @ t_grip for s in np.r_[np.arange(TURN_STEP, TURN, TURN_STEP), TURN]]
    turn = _chain(turns, approach[-1], "turning the knob")
    held = turns[-1]
    angles = [float(x) for x in np.r_[np.arange(SWING_STEP, end_deg, SWING_STEP), end_deg]]
    swing = _chain([door_motion(cell, x) @ held for x in angles], turn[-1], "opening the door")
    n_open, _, _ = door_plane(cell, end_deg)
    out = door_motion(cell, end_deg) @ held
    away = out.copy()
    away[:3, 3] += LEAVE * n_open
    leave = _chain(line(out, away), swing[-1], "off the knob")
    return Plan(pre, approach, turn, swing, angles, leave, {"pre": t_pre[:3, 3], "grip": grip})


# ---------------------------------------------------------------- running


def _path(hw, joints, speed: float, what: str) -> None:
    _check(hw.move_path([list(map(float, q)) for q in joints], speed=speed), what)


def _see(hw, cell: DoorCell, guess, viz=None) -> Look:
    frame = hw.rgbd()
    got = look(frame, cell, guess)
    if viz is not None and viz.on:
        from team_solution.cabinet import flange_cam as hand_eye

        viz.camera(frame, hand_eye(frame))
    log.info("knob at %s mm (%.0f mm from the guess), seen from %.2f m, %.0f deg off square; "
             "disc %.1f px", np.round(got.disc * 1000), 1000 * np.linalg.norm(got.disc - guess),
             got.distance, got.view_deg, got.px[2])  # fmt: skip
    return got


def open_by_knob(hw, cell: DoorCell, *, cabinet=None, planner: Planner | None = None,
                 confirm=None, scale: float = 1.0, end_deg: float = MAX_OPEN,
                 viz=None) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods). ``cell``: the CAD's
    poses; ``cabinet`` (4x4): where the cabinet really is, if known (the door's plane comes from
    it). ``planner``: plans the free moves around the cell (MoveIt); the contact moves are this
    module's lines and arcs either way. ``confirm(step)``: called before each step, may raise to
    stop. ``scale``: speed factor (new motions: 0.1, then 0.5, then 1). Returns what it saw and
    did: the two looks, the grip width, the door's angle.
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    fast, slow = SPEED * scale, SLOW * scale
    ref = cell
    if cabinet is not None:
        cell = ref.moved(np.asarray(cabinet, float))
    if planner is not None:
        planner.place(ref, None if cabinet is None else np.asarray(cabinet, float))
    if viz is not None and viz.on:
        viz.follow(hw)
    out: dict = {}
    n, _, up = door_plane(cell)

    confirm("home, gripper open")
    _go(hw, planner, HOME, 0.0, fast, "home")
    _check(hw.gripper("open"), "gripper open")

    # 1. far look: where the CAD has the knob
    guess = nominal_disc(cell)
    t_fc = _hand_eye(hw)
    q_far = _solve(look_pose(guess, n, up, FAR, t_fc), GRIP_SEED, "the far look")
    confirm("to the far look")
    _go(hw, planner, q_far, 0.0, fast, "far look")
    far = _see(hw, cell, guess, viz)
    out["far"] = far.disc.tolist()

    # 2. near look: in front of what the far look found
    q_near = _solve(look_pose(far.disc, n, up, NEAR, t_fc), q_far, "the near look")
    confirm("to the near look")
    _go(hw, planner, q_near, 0.0, fast, "near look")
    near = _see(hw, cell, far.disc, viz)
    jump = float(np.linalg.norm(near.disc - far.disc))
    if jump > AGREE:
        log.warning("near and far looks %.1f mm apart: looking again", jump * 1000)
        again = _see(hw, cell, near.disc, viz)
        if np.linalg.norm(again.disc - near.disc) > AGREE / 2:
            raise DoorError("the knob doesn't stay put between looks: a wrong detection?")
        near = again
    out["near"], out["looks_apart_mm"] = near.disc.tolist(), round(jump * 1000, 1)
    out["paddle_deg_off_up"] = round(float(np.degrees(np.arccos(near.along @ up))), 1)

    # 3. everything in contact, solved before the fingers touch
    p = plan(cell, near.disc, near.along, end_deg=end_deg)
    confirm("in front of the knob")
    _go(hw, planner, p.pre, 0.0, fast, "in front of the knob")
    confirm("in to the knob")
    _path(hw, p.approach, slow, "in to the knob")
    confirm("grip it")
    g = _check(hw.gripper("close", force_n=GRIP_FORCE), "grip")
    width = g.get("width_mm")
    out["grip_mm"] = width
    if not g.get("grip_detected") or width is None or abs(width - GRIP_MM) > GRIP_TOL_MM:
        _check(hw.gripper("open"), "gripper open")
        _path(hw, p.approach[::-1][1:] + [p.pre], slow, "out of the knob")
        raise DoorError(f"no grip on the paddle: {width} mm, {GRIP_MM:g} expected")

    # 4. turn it: the latch releases
    confirm(f"turn the knob {np.degrees(TURN):.0f} deg")
    _path(hw, p.turn, slow, "turning the knob")
    truth = dt._truth(hw)
    if truth is not None:
        log.info("knob %.0f deg, latched: %s (sim only: the truth)", truth["knob_deg"],
                 truth["locked"])  # fmt: skip
        if truth["locked"]:
            raise DoorError("the latch didn't release (sim only: the truth); holding the knob")

    # 5. pull the door open, holding the knob to the end: it lets go only there
    confirm(f"pull the door open to {end_deg:g} deg, holding the knob")
    for i in range(0, len(p.swing), CHUNK):
        _path(hw, p.swing[i : i + CHUNK], slow, "opening the door")
        truth = dt._truth(hw)
        log.info("door: %.0f deg planned%s", p.angles[min(i + CHUNK, len(p.angles)) - 1],
                 f", {truth['deg']:.1f} true (sim only)" if truth else "")  # fmt: skip
    out["open_deg"] = p.angles[-1]
    _check(hw.gripper("open"), "let go")
    confirm("straight out of the knob")
    _path(hw, p.leave, slow, "off the knob")
    confirm("home")
    if planner is not None:
        _go(hw, planner, HOME, end_deg, fast, "home")
    else:
        q = p.leave[-1]
        _path(hw, [[q[0], *dt.FOLD, q[5]], [0.0, *dt.FOLD, 0.0], HOME], fast, "fold in, home")
    truth = dt._truth(hw)
    if truth:
        out["truth"] = truth
        log.info("door (sim only, true): %s", truth)
    return out


def _hand_eye(hw) -> np.ndarray:
    """``T_flange_cam``: a frame's ``extrinsics`` (the server's), else ours (``cabinet``)."""
    from team_solution.cabinet import flange_cam as hand_eye

    return hand_eye(hw.rgbd())


def main(argv: list[str] | None = None, planner: Planner | None = None) -> int:
    """The command line; ``planner``: see ``open_by_knob`` (``team_green_ros``'s ``knob_task``
    passes MoveIt's)."""
    ap = argparse.ArgumentParser(prog="team_solution.knob", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's poses (.json)")
    ap.add_argument("--confirm", action="store_true", help="ask before each step")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--open-deg", type=float, default=MAX_OPEN, help="pull the door this far")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="where the cabinet is, if not where the CAD has it")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(args.url)
    cell = DoorCell.load(args.cell)
    term = dt.Terminal() if sys.stdin.isatty() and args.confirm else None
    try:
        out = open_by_knob(hw, cell, planner=planner, scale=args.scale, end_deg=args.open_deg,
                           cabinet=dt.cabinet_offset(cell, *args.cabinet) if args.cabinet else None,
                           confirm=term.ask if term else None)  # fmt: skip
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
