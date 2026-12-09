"""
Open the cabinet by its T-handle lock with the OnRobot 2FG7: see the knob, grip it on its axis,
turn it, and pull the door open by it in one grip.

The lock sits on the door's lock-side edge, where the CAD has its knob: a T, a black bar on a stem
out of the edge, the stem (the knob's axis, square to the edge) in the bar's middle and a white
disc on the bar's front, on the axis. Its sizes are ``knob.yaml``: change them there when measured
(the MuJoCo cell reads the same file). One image gives only the direction to the disc; the edge's
plane, from the CAD, gives the distance: the disc's centre is where the camera's ray through its
pixel meets the plane of the disc's face, ``disc_height_mm`` above the edge ("Plane-Constrained
Monocular Grasping of a T-Handle Cabinet Lock"). The plane's normal is the knob's axis; the bar's
direction in the image gives how the fingers turn. No depth: the D455 reads none this close. The
disc is found with OpenCV: ``HoughCircles``, then an ellipse fitted to its outline.

1. **far look**: the camera 45 cm from where the CAD has the knob, slanted 30 deg towards the
   robot (square is out of reach): the disc, the bar
2. **near look**: 22 cm square in front of what the far look found: the same, again (they must
   agree)
3. **grip**: the fingers on the bar's sides, the gripper's axis on the knob's; in straight along
   it, close, check the width (the bar's). The 2FG7's fingers must be mounted inwards (1-39 mm):
   outwards, as on the cell now, it closes to 33 mm at the least
4. **turn** the knob ``TURN`` about its axis: the latch releases
5. **open**: pull the door round its hinge to ``MAX_OPEN``, holding the knob all the way: it lets
   go only there, then backs off straight out and goes home. The edge turns towards the robot as
   the door opens: the arm follows it easily (the door task grips there for the same reason)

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
from pathlib import Path

import numpy as np

from team_solution import door as dt
from team_solution.door import CELL_FILE, HOME, DoorCell, DoorError, Planner, _check, _go, _solve
from team_solution.geometry import rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

# --- the lock, as the task knows it: the CAD and knob.yaml. The MuJoCo cell builds its own from
# the same: mujoco_cell.world.THANDLE_*; a test keeps the two the same. Door frame (m): x out of
# the lock-side edge, y up, z out of the front. The lock's frame: z its axis (out of the edge), y up
AXIS_DOOR = np.array([0.605, 1.245, 0.0375])  # where the axis meets the edge: the CAD's stem
LOCK_ROT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # lock -> door frame
KNOB_FILE = Path(__file__).with_name("knob.yaml")


def knob_size(path=KNOB_FILE) -> dict:
    """``knob.yaml`` in m: ``width``, ``length``, ``thickness`` (the bar), ``disc_height`` (the
    disc's face above the edge), ``disc_diameter``."""
    import yaml

    return {k[:-3]: float(v) / 1000 for k, v in yaml.safe_load(Path(path).read_text()).items()}


_SIZE = knob_size()
BAR_W, BAR_L, BAR_D = _SIZE["width"], _SIZE["length"], _SIZE["thickness"]  # the bar
DISC_D = _SIZE["disc_diameter"]
H_FACE = _SIZE["disc_height"]  # the edge -> the disc's face, along the axis
DISC_T = 0.001  # the disc proud of the bar (mujoco_cell.world.THANDLE_DISC_T)
TURN = np.radians(90.0)  # GUESS: its top towards the door's front; the latch goes at about 60

# --- the 2FG7, fingers mounted inwards: an external grip of 1-39 mm (mujoco_cell.world.TWOFG_*)
TCP_Z = 0.138  # flange -> the middle of the finger pads (mujoco_cell.world.TWOFG_TCP)
GRIP_TOL_MM = 1.5
GRIP_FORCE = 60  # N: GUESS, the least that turns the knob; raise it in steps on the robot
PAD_TIP = 0.006  # the TCP -> the fingertips (mujoco_cell.world: 144 mm less TWOFG_TCP)
GRIP_SHORT = 0.005  # the fingertips stop this far short of the bar's back: they hold the rest
# of its thickness and keep 1 cm off the door's edge, slanted as they come in (APPROACH)
GRIP_DEPTH = BAR_D - GRIP_SHORT  # the fingertips this far behind the bar's front

# --- the looks and the moves
FAR, NEAR = 0.45, 0.22  # m: camera -> the disc
# the far look is slanted towards the robot (the door's front) by this: square to the edge, 45 cm
# out, is beyond the UR20's reach (1 m beside the cabinet). Within MAX_VIEW
FAR_SLANT = np.radians(30)
AGREE = 0.010  # m: the near look may move the knob this far from the far look's, no further
PRE = 0.08  # m: the bar's front -> the fingertips, before going in
# the gripper comes in turned this far from the knob's axis towards the robot, about the bar's
# length: square to the edge the wrist is out of reach, and under 8 deg the arm flips as it pulls
# the door. The fingers then close on the bar's sides at this slant (the sim grips up to 15 deg),
# spanning a little more than its width: grip_mm()
APPROACH = np.radians(10)
IN_STEP = 0.01  # m between waypoints of the straight moves
TURN_STEP = np.radians(5)
SWING_STEP = 2.0  # deg
CHUNK = 5  # swing waypoints a move
MAX_OPEN = 90.0  # deg: the door is pulled this far before the fingers let go
LEAVE = 0.12  # m straight out of the knob after letting go
SPEED, SLOW = 0.6, 0.12  # rad/s: free moves, moves in contact
# IK seeds, from mujoco_cell.knob_plan's search: the arm shape that keeps the most clearance
# through the grip, the turn and the whole swing
GRIP_SEED = [0.82, -0.29, 0.43, -3.27, 0.58, 0.0]
ROLL = 1.0  # +1: the fingers close along the bar's width one way, -1: the other
# --- perception
SCALE_TOL = 0.15  # the disc's size may be this far off what its distance predicts
MAX_VIEW = np.radians(35)  # the ray and the door's normal; more: a pixel moves the point a lot
UP_TOL = np.radians(15)  # the bar this far off upright: it's turned, or wrongly found
ROI = 0.06  # m round where the disc is expected, searched in the image


# ---------------------------------------------------------------- geometry


def door_plane(cell: DoorCell, deg: float = 0.0) -> tuple[np.ndarray, float, np.ndarray]:
    """The door's lock-side edge at the lock: unit normal ``n`` (out of the edge: the knob's
    axis), ``d`` (``n.P = d`` for its points), and its up ``g`` (base frame)."""
    _, r = cell.door_frame(deg)
    n = r @ LOCK_ROT[:, 2]
    return n, float(n @ cell.door_point(AXIS_DOOR, deg)), r @ LOCK_ROT[:, 1]


def nominal_disc(cell: DoorCell) -> np.ndarray:
    """Where the CAD has the disc's centre (base frame)."""
    return cell.door_point(AXIS_DOOR + LOCK_ROT @ [0.0, 0.0, H_FACE])


def grip_mm(angle: float = APPROACH) -> float:
    """The width the fingers stop at: the bar's, closed on at ``angle`` (the way in's slant)."""
    return 1000 * (BAR_W * np.cos(angle) + BAR_D * np.sin(angle))


def front(cell: DoorCell, deg: float = 0.0) -> np.ndarray:
    """The door's front (base frame): towards the robot when shut."""
    return cell.door_frame(deg)[1][:, 2]


def far_view(cell: DoorCell) -> np.ndarray:
    """The far look's direction from the knob to the camera: out of the edge, slanted
    ``FAR_SLANT`` towards the door's front (the robot)."""
    n, _, _ = door_plane(cell)
    return np.cos(FAR_SLANT) * n + np.sin(FAR_SLANT) * front(cell)


def way_in(cell: DoorCell, a, angle: float = APPROACH) -> np.ndarray:
    """The gripper's way in, from the knob out (unit, base frame): the knob's axis turned
    ``angle`` about the bar's length ``a``, towards the door's front."""
    n, _, _ = door_plane(cell)
    out = rotvec_to_matrix(np.asarray(a) * angle) @ n
    if out @ front(cell) < 0:
        out = rotvec_to_matrix(-np.asarray(a) * angle) @ n
    return out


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
    """Flange pose (4x4) that puts the camera ``dist`` from ``target`` along ``n`` (unit),
    looking at it (its optical axis along ``-n``), the image upright (``up``)."""
    t_cam = frame_of(np.cross(-np.asarray(up), -np.asarray(n)), -np.asarray(n),
                     np.asarray(target) + dist * np.asarray(n))  # fmt: skip
    # OpenCV: x right, y down, z forward; x = y cross z with y = -up
    return t_cam @ np.linalg.inv(t_flange_cam)


def tool_pose(tcp, n, a) -> np.ndarray:
    """Flange pose (4x4) for the 2FG7's TCP at ``tcp``, its axis along ``-n`` (in), the
    fingers closing along ``a``."""
    t = frame_of(a, -np.asarray(n), tcp)
    t[:3, 3] -= TCP_Z * t[:3, 2]
    return t


def grip_point(disc, n) -> np.ndarray:
    """The TCP on the bar: on the axis, the fingertips ``GRIP_DEPTH`` in."""
    depth = DISC_T + GRIP_DEPTH - PAD_TIP
    return np.asarray(disc) - depth * np.asarray(n)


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
TWOFG_OPEN = 0.039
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
    """The lock on the door open ``deg`` (plate and upright bar as one box), for MoveIt."""
    from team_solution.scene import Box

    c = cell if cabinet is None else cell.moved(np.asarray(cabinet, float))
    origin, r = c.door_frame(deg)
    size = np.array([0.050, max(0.110, BAR_L), H_FACE])
    centre = AXIS_DOOR + LOCK_ROT @ [0.0, 0.0, H_FACE / 2]
    return {"lock": Box(size, origin + r @ centre, r @ LOCK_ROT)}


def without_rocker(scene):
    """``scene`` (``CellScene``) with the CAD's rocker knob taken off the door's edge: our lock,
    the T-handle, is there instead (``lock_shapes``)."""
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


def find_disc(color: np.ndarray, uv, r_px: float, half: int) -> dict | None:
    """
    The white disc near pixel ``uv``, about ``r_px`` in radius, searched ``half`` px either side.
    OpenCV: ``HoughCircles`` (radius 0.7-1.3 ``r_px``) gives the candidates, bright inside; the
    best fits the expected radius and lies nearest ``uv``. Its centre is then refined to a fraction
    of a pixel by an ellipse (``fitEllipse``) fitted to the disc's outline (at a slant it is an
    ellipse, whose centre is the better estimate). ``None`` if there is none.
    """
    import cv2

    h, w = color.shape[:2]
    x0, y0 = max(0, int(uv[0] - half)), max(0, int(uv[1] - half))
    x1, y1 = min(w, int(uv[0] + half)), min(h, int(uv[1] + half))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    gray = cv2.cvtColor(np.ascontiguousarray(color[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2GRAY)
    blur = cv2.medianBlur(gray, 3 if r_px < 12 else 5)
    found = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=max(4.0, 3 * r_px),
                             param1=100, param2=max(6, int(0.6 * r_px)),
                             minRadius=max(2, int(0.7 * r_px)),
                             maxRadius=int(np.ceil(1.3 * r_px)) + 1)  # fmt: skip
    if found is None:
        return None
    best = None
    for cu, cv_, r in found[0]:
        yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
        dist = np.hypot(xx - cu, yy - cv_)
        inside, ring = gray[dist < 0.6 * r], gray[(dist > 1.3 * r) & (dist < 1.8 * r)]
        if inside.size == 0 or ring.size == 0 or inside.mean() < ring.mean() + 40:
            continue  # not a bright disc on something darker
        score = abs(np.log(r / r_px)) + np.hypot(cu + x0 - uv[0], cv_ + y0 - uv[1]) / half
        if best is None or score < best[0]:
            best = (score, cu, cv_, r, float(inside.mean()), float(ring.mean()))
    if best is None:
        return None
    _, cu, cv_, r, bright, dark = best
    # the outline: the disc's pixels, brighter than half-way to its surround, round the centre
    k = int(np.ceil(1.8 * r))
    xa, ya = max(0, int(cu) - k), max(0, int(cv_) - k)
    patch = gray[ya : int(cv_) + k + 1, xa : int(cu) + k + 1]
    mask = (patch > (bright + dark) / 2).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    near = [c for c in contours if len(c) >= 6
            and cv2.pointPolygonTest(c, (float(cu - xa), float(cv_ - ya)), False) >= 0]  # fmt: skip
    if near:
        (eu, ev), axes, _ = cv2.fitEllipse(max(near, key=cv2.contourArea))
        if min(axes) / max(axes) > 0.6:
            cu, cv_, r = eu + xa, ev + ya, float(np.sqrt(axes[0] * axes[1])) / 2
    return {"u": float(cu + x0), "v": float(cv_ + y0), "r": float(r), "brightness": bright}


def find_bar(color: np.ndarray, disc: dict, len_px: float) -> np.ndarray | None:
    """
    The bar's direction in the image (unit (du, dv), either way round: a T has no far end): the
    dark blob that holds the disc (OpenCV: threshold, ``connectedComponents``), its long side
    (``minAreaRect``). ``None`` if none is found.
    """
    import cv2

    h, w = color.shape[:2]
    half = int(1.3 * len_px)
    x0, y0 = max(0, int(disc["u"] - half)), max(0, int(disc["v"] - half))
    x1, y1 = min(w, int(disc["u"] + half)), min(h, int(disc["v"] + half))
    gray = cv2.cvtColor(np.ascontiguousarray(color[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2GRAY)
    cu, cv_ = disc["u"] - x0, disc["v"] - y0
    yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
    dist = np.hypot(xx - cu, yy - cv_)
    # the bar is the darkest thing round the disc: its level from a ring just outside the disc
    ring = gray[(dist > 1.3 * disc["r"]) & (dist < 1.8 * disc["r"])]
    if ring.size == 0:
        return None
    mask = ((gray < np.percentile(ring, 25) + 25) | (dist < 1.2 * disc["r"] + 1)).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask, connectivity=4)
    lab = labels[int(round(cv_)), int(round(cu))]
    ys, xs = np.nonzero(labels == lab)
    if lab == 0 or len(xs) > 6 * len_px**2:  # none, or leaked into the dark door: no outline
        return None
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if max(rw, rh) < 0.6 * len_px:
        return None
    t = np.radians(ang if rw >= rh else ang + 90.0)
    d = np.array([np.cos(t), np.sin(t)])
    return d


@dataclass
class Look:
    disc: np.ndarray  # the disc's centre (base frame)
    along: np.ndarray  # the bar's direction, axis -> far end, in the door's plane (base)
    distance: float  # camera -> disc along the ray (m)
    px: tuple  # (u, v, r)
    view_deg: float  # the ray against the door's normal


def look(frame: dict, cell: DoorCell, guess, t_flange_cam=None) -> Look:
    """
    The knob in one frame: the disc's pixel, its ray onto the door's plane shifted out to the disc's
    face (the CAD's ``cell``), and the bar's direction. ``guess``: where the knob is thought to
    be (base frame): the search starts at its pixel. Raises ``DoorError`` when a check fails: no
    disc, a size that doesn't fit its distance, too slanted a view, a bar off upright.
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
    way = find_bar(np.asarray(frame["color"]), disc, k["fx"] * BAR_L / s)
    if way is None:
        raise DoorError("no bar round the disc")
    q, _, _ = ray_plane(disc["u"] + 20 * way[0], disc["v"] + 20 * way[1], k, t_bc, n, d_face)
    along = (q - p) / np.linalg.norm(q - p)
    along *= np.sign(along @ up) or 1.0  # the way that points up
    off = float(np.arccos(np.clip(along @ up, -1, 1)))
    if off > UP_TOL:
        raise DoorError(f"the bar is {np.degrees(off):.0f} deg off upright: turned already?")
    return Look(p, along, s, (disc["u"], disc["v"], disc["r"]), float(np.degrees(view)))


def detect(frame: dict, cell: DoorCell, guess, t_flange_cam=None) -> tuple[Look | None, str]:
    """``look``, but a failed check is the reason (``(None, why)``), not an error."""
    try:
        return look(frame, cell, guess, t_flange_cam), ""
    except (DoorError, ValueError) as err:
        return None, str(err)


def annotate(frame: dict, cell: DoorCell, guess, got: Look | None = None, why: str = "",
             t_flange_cam=None, label: str = "") -> np.ndarray:  # fmt: skip
    """
    The frame's colour image (RGB) with what the detector did drawn on it: the search box round
    where the knob was expected (grey), the disc it found (green circle and centre) and the bar
    (green line through it), or why it found none (red). For RViz (``knob_task``), or to save.
    """
    import cv2

    from team_solution.cabinet import flange_cam as hand_eye
    from team_solution.cabinet import frame_flange

    img = np.ascontiguousarray(np.asarray(frame["color"])[..., :3]).copy()
    t_fc = hand_eye(frame) if t_flange_cam is None else np.asarray(t_flange_cam, float)
    t_bc = frame_flange(frame) @ t_fc
    k = frame["intrinsics"]
    grey, green, red = (170, 170, 170), (40, 230, 60), (255, 50, 50)
    font, lines = cv2.FONT_HERSHEY_SIMPLEX, [label] if label else []
    s0 = float(np.linalg.norm(np.asarray(guess) - t_bc[:3, 3]))
    if (np.linalg.inv(t_bc) @ np.r_[guess, 1.0])[2] > 0:  # in front of the camera
        uv, half = project(guess, t_bc, k), int(k["fx"] * ROI / s0)
        c = tuple(int(round(x)) for x in uv)
        cv2.rectangle(img, (c[0] - half, c[1] - half), (c[0] + half, c[1] + half), grey, 1)
        cv2.drawMarker(img, c, grey, cv2.MARKER_TILTED_CROSS, 12, 1)
    if got is not None:
        u, v, r = got.px
        sh = 16  # sub-pixel drawing: 4 fractional bits
        cv2.circle(img, (int(u * sh), int(v * sh)), int(r * sh), green, 2, cv2.LINE_AA, 4)
        cv2.drawMarker(img, (int(round(u)), int(round(v))), green, cv2.MARKER_CROSS, 10, 1)
        ends = [project(got.disc + e * BAR_L / 2 * got.along, t_bc, k) for e in (-1, 1)]
        cv2.line(img, *(tuple(int(round(x)) for x in e) for e in ends), green, 2, cv2.LINE_AA)
        off = 1000 * float(np.linalg.norm(got.disc - nominal_disc(cell)))
        lines += [f"disc ({u:.1f}, {v:.1f}) px, r {r:.1f} px",
                  f"{got.distance:.3f} m away, {got.view_deg:.0f} deg off square",
                  f"{off:.1f} mm from the CAD's knob"]  # fmt: skip
    else:
        lines.append(why or "no knob")
    scale = img.shape[1] / 1280
    for i, text in enumerate(lines):
        org = (int(12 * scale), int((30 + 30 * i) * scale))
        cv2.putText(img, text, org, font, 0.7 * scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, font, 0.7 * scale, green if got is not None else red, 1,
                    cv2.LINE_AA)  # fmt: skip
    return img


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
         roll: float = ROLL, angle: float = APPROACH) -> Plan:  # fmt: skip
    """
    The grip, the turn, the swing and the way out, for the knob's disc at ``disc`` with the bar
    along ``along`` (base frame; from a look), the door's hinge from ``cell``. Each move continues
    from the one before (the arm keeps its shape); ``DoorError`` where it can't.
    """
    n, _, _ = door_plane(cell)
    a = np.asarray(along, float)
    axis = np.asarray(disc) - H_FACE * n  # the knob's axis at the door's edge
    way = way_in(cell, a, angle)
    close = np.cross(a, way)  # across the bar: the fingers close on its sides
    grip = grip_point(disc, n)
    t_grip = tool_pose(grip, way, roll * close)
    t_pre = tool_pose(grip + (PRE + BAR_D / 2) * way, way, roll * close)
    pre = _solve(t_pre, seed or GRIP_SEED, "in front of the knob")
    approach = _chain(line(t_pre, t_grip), pre, "in to the knob")
    turns = [about(axis, n, s) @ t_grip for s in np.r_[np.arange(TURN_STEP, TURN, TURN_STEP), TURN]]
    turn = _chain(turns, approach[-1], "turning the knob")
    held = turns[-1]
    angles = [float(x) for x in np.r_[np.arange(SWING_STEP, end_deg, SWING_STEP), end_deg]]
    swing = _chain([door_motion(cell, x) @ held for x in angles], turn[-1], "opening the door")
    out = door_motion(cell, end_deg) @ held
    away = out.copy()
    away[:3, 3] -= LEAVE * out[:3, 2]  # back along the gripper's axis
    leave = _chain(line(out, away), swing[-1], "off the knob")
    return Plan(pre, approach, turn, swing, angles, leave, {"pre": t_pre[:3, 3], "grip": grip})


# ---------------------------------------------------------------- running


def _path(hw, joints, speed: float, what: str) -> None:
    _check(hw.move_path([list(map(float, q)) for q in joints], speed=speed), what)


def _see(hw, cell: DoorCell, guess, viz=None, seen=None) -> Look:
    frame = hw.rgbd()
    got, why = detect(frame, cell, guess)
    if seen is not None:
        seen(frame, guess, got, why)
    if got is None:
        raise DoorError(why)
    if viz is not None and viz.on:
        from team_solution.cabinet import flange_cam as hand_eye

        viz.camera(frame, hand_eye(frame))
    log.info("knob at %s mm (%.0f mm from the guess), seen from %.2f m, %.0f deg off square; "
             "disc %.1f px", np.round(got.disc * 1000), 1000 * np.linalg.norm(got.disc - guess),
             got.distance, got.view_deg, got.px[2])  # fmt: skip
    return got


def open_by_knob(hw, cell: DoorCell, *, cabinet=None, planner: Planner | None = None,
                 confirm=None, scale: float = 1.0, end_deg: float = MAX_OPEN,
                 viz=None, seen=None) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods). ``cell``: the CAD's
    poses; ``cabinet`` (4x4): where the cabinet really is, if known (the door's plane comes from
    it). ``planner``: plans the free moves around the cell (MoveIt); the contact moves are this
    module's lines and arcs either way. ``confirm(step)``: called before each step, may raise to
    stop. ``seen(frame, guess, look, why)``: called with each look's frame and what was found in
    it (``look`` ``None``: nothing, ``why``), e.g. to show it (``annotate``). ``scale``: speed
    factor (new motions: 0.1, then 0.5, then 1). Returns what it saw and did: the two looks, the
    grip width, the door's angle.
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
    q_far = _solve(look_pose(guess, far_view(cell), up, FAR, t_fc), GRIP_SEED, "the far look")
    confirm("to the far look")
    _go(hw, planner, q_far, 0.0, fast, "far look")
    far = _see(hw, cell, guess, viz, seen)
    out["far"] = far.disc.tolist()

    # 2. near look: in front of what the far look found
    q_near = _solve(look_pose(far.disc, n, up, NEAR, t_fc), q_far, "the near look")
    confirm("to the near look")
    _go(hw, planner, q_near, 0.0, fast, "near look")
    near = _see(hw, cell, far.disc, viz, seen)
    jump = float(np.linalg.norm(near.disc - far.disc))
    if jump > AGREE:
        log.warning("near and far looks %.1f mm apart: looking again", jump * 1000)
        again = _see(hw, cell, near.disc, viz, seen)
        if np.linalg.norm(again.disc - near.disc) > AGREE / 2:
            raise DoorError("the knob doesn't stay put between looks: a wrong detection?")
        near = again
    out["near"], out["looks_apart_mm"] = near.disc.tolist(), round(jump * 1000, 1)
    out["bar_deg_off_up"] = round(float(np.degrees(np.arccos(near.along @ up))), 1)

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
    if not g.get("grip_detected") or width is None or abs(width - grip_mm()) > GRIP_TOL_MM:
        _check(hw.gripper("open"), "gripper open")
        _path(hw, p.approach[::-1][1:] + [p.pre], slow, "out of the knob")
        raise DoorError(f"no grip on the bar: {width} mm, {grip_mm():.1f} expected")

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


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="team_solution.knob", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's poses (.json)")
    ap.add_argument("--confirm", action="store_true", help="ask before each step")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--open-deg", type=float, default=MAX_OPEN, help="pull the door this far")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="where the cabinet is, if not where the CAD has it")  # fmt: skip
    return ap


def load_cell(args) -> tuple[DoorCell, np.ndarray | None]:
    """The CAD's cell and where the cabinet is (``--cell``, ``--cabinet``)."""
    cell = DoorCell.load(args.cell)
    return cell, dt.cabinet_offset(cell, *args.cabinet) if args.cabinet else None


def main(argv: list[str] | None = None, planner: Planner | None = None, seen=None) -> int:
    """The command line; ``planner``, ``seen``: see ``open_by_knob`` (``team_green_ros``'s
    ``knob_task`` passes MoveIt's, and shows the looks in RViz)."""
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(args.url)
    cell, cabinet = load_cell(args)
    term = dt.Terminal() if sys.stdin.isatty() and args.confirm else None
    try:
        out = open_by_knob(hw, cell, planner=planner, scale=args.scale, end_deg=args.open_deg,
                           cabinet=cabinet, confirm=term.ask if term else None,
                           seen=seen)  # fmt: skip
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
