"""
knob_workflow: the whole knob task in one command:

1. **The knob's side face** (its plane: the knob's axis is its normal):
   - default, **ICP**: the cabinet's CAD fitted to the depth from **live1, live2, live3** merged
     (``ICP_POSES``: 14.12.'s capture poses, data/captures/20261214-101113-live, the camera
     ~0.9 m off the face; ``--icp-poses``). The search below covers what ICP leaves, the touch
     takes the depth;
   - ``--aruco``: a marker (``ARUCO``, flat on the door's lock-side edge, near the knob) from
     **pose3** (11.12.'s), else from pose2.
2. **Square to the face**: the flange's z along its normal, the camera ``SEARCH_DIST`` out on the
   normal through where the knob should be (ICP) or the marker. Wrist 3 turns ``ROLL_STEP`` at a
   time; at each stop the camera looks for the knob (the silver disc on the black bar,
   ``knob.look``) within ``SEARCH_R`` (and the marker again: square on, it gives the face more
   exactly). Two looks within ``knob.AGREE`` of each other: the knob is there.
3. **Straight on**: the cabinet placed from the face and the knob (the CAD only for the hinge,
   which the force corrects as the door opens), then ``knob.open_by_knob`` from there: in front
   of the knob, the grip (touch, centring), the turn, the door pulled open with the hinge fit
   running. ``--near-look``: the 18 cm square look first.

    python -m team_solution.knob_workflow --url http://localhost:8080 --confirm --scale 0.1
    make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--confirm --scale 0.1"  # + RViz

``--find-only`` stops after step 2 (back home). Moves are joint moves, not collision-checked:
watch them at ``--scale 0.1`` first. It reaches the robot only through the hardware server.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from team_solution import cabinet, knob, params
from team_solution import door as dt
from team_solution.cabinet import flange_cam, frame_flange
from team_solution.door import CELL_FILE, HOME, DoorCell, DoorError, _check
from team_solution.geometry import fk_matrix, ik, matrix_to_posture
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

# rad. slot 11.12. (data/captures/20261211-124123/poses.json, the goals): pose3, pose2 both see
# the knob's side face from the robot's side, pose3 nearer: the marker's (--aruco).
# 14.12. (data/captures/20261214-101113-live, freedrive, saved by d455_view): live1-3, the camera
# ~0.9 m off the face, 0.74-0.98 m high: ICP's (as team_solution.side_plane's)
POSES = {
    "pose3": [0.2066655158996582, -1.3652129483274003, 1.7465360800372522,
              -0.5940745633891602, -0.460090462361471, 0.16387391090393066],
    "pose2": [0.3735004599267865, -1.384744228532301, 1.211782099659663,
              -0.6445500927615059, -0.2993239667170275, 2.3886576142794396],
    "live1": [0.4008849859237671, -1.1245289903930207, 1.0726006666766565,
              -0.47576196611437993, -0.16290837923158819, 2.0023834705352783],
    "live2": [0.40077686309814453, -1.1129235488227387, 0.9472058455096644,
              -0.3619377178004761, -0.1629427115069788, 2.0023422241210938],
    "live3": [0.4009871780872345, -1.112478957777359, 1.2802694479571741,
              -0.6949368280223389, -0.16277867952455694, 2.0017993450164795],
}  # fmt: skip
ICP_POSES = ("live1", "live2", "live3")  # the depth from each, merged
ARUCO = {"dict": "DICT_4X4_50", "id": 0, "side": 0.05}  # side: the black square, m
MARKER_DEPTH = 0.0  # m: the marker's face this far out of the knob's edge (paper on the edge: 0)
KNOB_BELOW = 0.12  # m: the knob's axis this far below the marker's centre (15.12.: 120 mm)
MARGIN = 0.25  # the paper's white margin round the black square, x its side (blacked out too)
SEARCH_DIST = (0.30, 0.26, 0.22)  # m: the camera from the face, square to it: the first in
# reach (the fingertips 15 cm, 11, 7 off it). Square at 35 cm is out of reach at 11.12.'s cabinet
SEARCH_R = 0.20  # m: the knob within this of the marker
ROLL_STEP = np.radians(45.0)  # wrist 3 between looks
ROLLS = 8  # looks at most: a whole turn
SQUARE_VIEW = 30.0  # deg: a marker seen within this of square refines the face
ICP_FRAMES = 3  # depth frames per pose for ICP
SCREEN_IK = 300  # iterations: the quick IK that screens the square looks out of reach


@dataclass
class Marker:
    t: np.ndarray  # 4x4, base <- marker: z out of the face, origin at its centre
    corners: np.ndarray  # 4x2 px (undistorted image)
    distance: float  # m, camera -> centre
    view_deg: float  # the camera's direction against the face's normal

    @property
    def centre(self) -> np.ndarray:
        return self.t[:3, 3]

    @property
    def n(self) -> np.ndarray:
        return self.t[:3, 2]


class Show:
    """What the workflow tells a viewer as it goes (RViz: ``team_green_ros.knob_workflow``).
    Here it does nothing."""

    def step(self, text: str) -> None: ...

    def marker(self, frame: dict, mk: Marker | None, where: str) -> None: ...

    def cloud(self, frames: list, name: str) -> None:
        """RGB-D frames (``hw.rgbd()``'s): the whole depth, coloured (on the robot). ``name``:
        ``icp`` (kept), ``look`` (the last look's, replaced by the next)."""

    def icp(self, cell: DoorCell, cloud, rms: float, inliers: float, cad=None) -> None:
        """ICP's fit: the cabinet where it puts it (``cell``; ``cad``: its CAD's points there),
        the depth it used."""

    def rough(self, cell: DoorCell, guess, r: float, how: str) -> None:
        """The knob before it is seen: where the face (``how``: ICP or the marker) puts it, the
        search ``r`` round it."""

    def look(self, frame: dict, cell: DoorCell, guess, got, why: str, label: str) -> None: ...

    def look_task(self, frame: dict, guess, got, why: str) -> None:
        """``open_by_knob``'s ``seen``: its far and near looks."""

    def knob(self, disc, n, along) -> None: ...

    def cabinet(self, cell: DoorCell) -> None: ...

    def hinge_fit(self, cell: DoorCell, deg: float, end_deg: float) -> None:
        """``open_by_knob``'s ``fitted``: the hinge where the force puts it, the door at ``deg``;
        the knob's way on from there to ``end_deg``."""

    def inner_face(self, p, n, tcp=None) -> None:
        """``latch_workflow``: the door's inner face (a point, its normal), the TCP square to it."""

    def path(self, joints: list) -> None: ...


class Shown:
    """``hw`` that shows each motion's joints (``Show.path``) before it starts."""

    def __init__(self, hw, show: Show) -> None:
        self._hw, self._show = hw, show

    def __getattr__(self, name):
        return getattr(self._hw, name)

    def move_joints(self, joints, *a, **kw):
        self._show.path([self._hw.joints(), list(joints)])
        return self._hw.move_joints(joints, *a, **kw)

    def move_path(self, waypoints, *a, **kw):
        self._show.path([self._hw.joints(), *waypoints])
        return self._hw.move_path(waypoints, *a, **kw)

    def run_trajectory(self, times, positions, *a, **kw):
        self._show.path([self._hw.joints(), *positions])
        return self._hw.run_trajectory(times, positions, *a, **kw)


# ---------------------------------------------------------------- seeing


def undistorted(frame: dict) -> dict:
    """The frame with its colour image undistorted (OpenCV's model: the D455's colour stream,
    ``inverse_brown_conrady``, deprojects as ``undistortPoints``), the intrinsics kept: the
    knob's ray and the marker's pose are then right off the image's middle too."""
    import cv2

    k = frame["intrinsics"]
    d = np.asarray(k.get("distortion") or [0.0] * 5, float)
    if not d.any():
        return frame
    m = _k(k)
    return {**frame, "color": cv2.undistort(np.ascontiguousarray(frame["color"]), m, d, None, m)}


def _k(k: dict) -> np.ndarray:
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], float)


def _corners(gray, dictionary: str):
    """ArUco corners and ids (OpenCV 4.6, the ROS image's, and 4.7+)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if hasattr(cv2.aruco, "ArucoDetector"):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(gray)
    else:
        p = cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=p)
    return corners, ids


def find_marker(frame: dict, aruco: dict = ARUCO) -> Marker | None:
    """The marker ``aruco["id"]`` in an (undistorted) frame, its pose in the base frame (OpenCV
    ``solvePnP``, ``IPPE_SQUARE``), or ``None``."""
    import cv2

    gray = cv2.cvtColor(np.ascontiguousarray(frame["color"][..., :3]), cv2.COLOR_RGB2GRAY)
    corners, ids = _corners(gray, aruco["dict"])
    if ids is None:
        return None
    hit = [c for c, i in zip(corners, ids.ravel(), strict=True) if i == aruco["id"]]
    if not hit:
        return None
    px = hit[0].reshape(4, 2).astype(float)
    h = aruco["side"] / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, px, _k(frame["intrinsics"]), None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)  # fmt: skip
    if not ok:
        return None
    t_cm = np.eye(4)
    t_cm[:3, :3], t_cm[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    t_bc = frame_flange(frame) @ flange_cam(frame)
    t = t_bc @ t_cm
    to_cam = t_bc[:3, 3] - t[:3, 3]
    dist = float(np.linalg.norm(to_cam))
    if to_cam @ t[:3, 2] < 0:  # its z faces the camera
        t[:3, 1:3] *= -1
    view = float(np.degrees(np.arccos(np.clip(to_cam @ t[:3, 2] / dist, -1, 1))))
    return Marker(t, px, dist, view)


def upright(n) -> np.ndarray:
    """The face's up: the vertical, square to ``n`` (the cabinet stands upright)."""
    up = np.array([0.0, 0.0, 1.0]) - n[2] * np.asarray(n)
    return up / np.linalg.norm(up)


def placed(cell: DoorCell, n, at, disc: bool = False) -> np.ndarray:
    """4x4 that moves the CAD's cabinet so its knob's edge has normal ``n`` (upright), and its
    knob's axis meets the edge at ``at`` (``disc``: its disc's centre is ``at``)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    n0, _, up0 = knob.door_plane(cell)

    def axes(a, up):
        return np.column_stack([a, np.cross(up, a), up])

    r = axes(n, upright(n)) @ axes(n0, up0).T
    p0 = knob.nominal_disc(cell) if disc else cell.door_point(knob.AXIS_DOOR)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, np.asarray(at, float) - r @ p0
    return t


def masked(frame: dict, centre, side: float, n=None) -> dict:
    """The frame with the marker at ``centre`` (base frame, its white margin too) painted
    black: no disc is found on it, seen in this frame or not (the fingers can hide part).
    ``n``: the face's normal: the paper's square (upright) only, so the knob's handle just
    below it stays; without it a circle as wide as the marker."""
    import cv2

    t_bc = frame_flange(frame) @ flange_cam(frame)
    c = np.linalg.inv(t_bc) @ np.r_[centre, 1.0]
    if c[2] <= 0:
        return frame
    k = frame["intrinsics"]
    img = np.ascontiguousarray(frame["color"]).copy()
    if n is not None:
        up = upright(n)
        h, a = side * (0.5 + MARGIN), np.cross(up, n)
        pts = [knob.project(np.asarray(centre) + h * (i * a + j * up), t_bc, k)
               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # fmt: skip
        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], (0, 0, 0))
        return {**frame, "color": img}
    uv = knob.project(centre, t_bc, k)
    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), int(k["fx"] * side / c[2]) + 2,
               (0, 0, 0), -1)  # fmt: skip
    return {**frame, "color": img}


@dataclass
class Face:
    """The knob's side face: from ICP (``fixed``: its normal and where the knob's axis meets it),
    or from the markers seen (the square looks' only, once there are)."""

    marks: list = field(default_factory=list)
    depth: float = MARKER_DEPTH
    fixed: tuple | None = None
    below: float = 0.0  # the knob's axis this far below the markers' centre

    @classmethod
    def of(cls, cell: DoorCell) -> Face:
        """The face where ``cell`` (ICP's) has it, centred on its knob's axis."""
        n, _, _ = knob.door_plane(cell)
        return cls(fixed=(n, cell.door_point(knob.AXIS_DOOR)), depth=0.0)

    def add(self, mk: Marker) -> None:
        if self.fixed is not None:
            return
        if mk.view_deg <= SQUARE_VIEW:
            self.marks = [m for m in self.marks if m.view_deg <= SQUARE_VIEW]
        elif any(m.view_deg <= SQUARE_VIEW for m in self.marks):
            return
        self.marks.append(mk)

    @property
    def n(self) -> np.ndarray:
        """Horizontal: the cabinet stands upright on the floor (a marker's few tenths of a
        degree of tilt would lean the hinge, and the held door would strain against it)."""
        n = np.array(self.fixed[0] if self.fixed else np.mean([m.n for m in self.marks], axis=0))
        n[2] = 0.0
        return n / np.linalg.norm(n)

    @property
    def tilt_deg(self) -> float:
        """How far the markers' normal is off horizontal (not used: a check)."""
        n = self.fixed[0] if self.fixed else np.mean([m.n for m in self.marks], axis=0)
        return float(np.degrees(np.arcsin(n[2] / np.linalg.norm(n))))

    @property
    def edge(self) -> np.ndarray:
        """The search's centre on the knob's edge plane: the marker's, or ICP's knob axis."""
        if self.fixed is not None:
            return np.asarray(self.fixed[1], float)
        return self.marker - self.depth * self.n - self.below * upright(self.n)

    @property
    def marker(self) -> np.ndarray:
        """The markers' centre (on the paper)."""
        return np.mean([m.centre for m in self.marks], axis=0)


# ---------------------------------------------------------------- the steps


def _to(hw, q, speed: float, what: str) -> None:
    knob._path(hw, [list(q)], speed, what)
    knob._still(hw)


def first_marker(hw, poses: dict, order, aruco: dict, speed: float, confirm, show: Show):
    """To each pose in ``order`` until the marker is seen: ``(pose's name, Marker)``."""
    for name in order:
        confirm(f"to {name}: look for the ArUco marker")
        _to(hw, poses[name], speed, name)
        frame = undistorted(hw.rgbd())
        mk = find_marker(frame, aruco)
        show.marker(frame, mk, name)
        if mk is not None:
            log.info("marker %d from %s: %.2f m away, %.0f deg off square, at %s mm",
                     aruco["id"], name, mk.distance, mk.view_deg,
                     np.round(1000 * mk.centre))  # fmt: skip
            return name, mk
        log.warning("no marker %d (%s) from %s", aruco["id"], aruco["dict"], name)
    raise DoorError(f"the ArUco marker {aruco['id']} ({aruco['dict']}) isn't seen from "
                    f"{', '.join(order)}: is it on the knob's side face, flat, lit?")  # fmt: skip


def square_views(face: Face, t_fc, seed=knob.FAR_SEED,
                 dists=SEARCH_DIST) -> list[list[float]]:  # fmt: skip
    """Joints square to the face (the flange's z into it), the first of ``dists`` out in reach,
    the camera on the marker's normal (the flange's axis there, the fingers would hide it), wrist
    3 turned ``ROLL_STEP`` more each (the way its range allows): the camera circles the
    flange's axis, the marker stays in view. ``seed``: the arm's shape (the far look's: reached
    as it is, ``wrist_first``)."""
    n = face.n
    a = np.cross(upright(n), n)
    tries = []  # (dist, the flange where the camera is on the normal), each of its turns
    for dist in dists:
        for roll in np.radians(np.arange(0, 360, 15)):
            x = np.cos(roll) * a + np.sin(roll) * np.cross(n, a)
            t = knob.frame_of(x, -n, np.zeros(3))
            t[:3, 3] = face.edge + (face.depth + dist) * n - t[:3, :3] @ np.asarray(t_fc)[:3, 3]
            tries.append((dist, t))
    # a short IK first, each (the full one, ~6 s for each out of reach, took minutes), then the
    # full one only where the short one found it; none found: the full one for each, as before
    q0 = None
    for dist, t in tries:
        if ik(matrix_to_posture(t), seed, iterations=SCREEN_IK) is not None:
            try:
                q0 = dt._solve(t, seed, "square to the marker")
                break
            except DoorError:
                continue
    if q0 is None:
        for dist, t in tries:
            try:
                q0 = dt._solve(t, seed, "square to the marker")
                break
            except DoorError:
                continue
        else:
            raise DoorError(f"square to the marker: out of reach {dists} m out, any wrist 3")
    log.info("square to the marker, the camera %.2f m out", dist)
    sign = -1.0 if q0[5] + (ROLLS - 1) * ROLL_STEP > dt.LIMIT else 1.0
    return [[*q0[:5], q0[5] + sign * k * ROLL_STEP] for k in range(ROLLS)]


def search(hw, cell: DoorCell, face: Face, views, aruco: dict | None, speed: float, confirm,
           show: Show) -> knob.Look:  # fmt: skip
    """Wrist 3 round, a look at each stop, until two looks agree (``knob.AGREE``). ``aruco``:
    the marker looked for too (and blacked out), else ``None`` (ICP's face)."""
    looks: list[knob.Look] = []
    plane = cell.moved(placed(cell, face.n, face.edge))
    show.rough(plane, knob.nominal_disc(plane), SEARCH_R, "the marker" if aruco else "ICP")
    for k, q in enumerate(views):
        deg = np.degrees(q[5] - views[0][5])
        confirm(f"wrist 3 to {deg:+.0f} deg: look for the knob")
        _to(hw, q, speed, "square to the face")
        frame = undistorted(hw.rgbd())
        show.cloud([frame], "look")
        seen = frame
        if aruco is not None:
            mk = find_marker(frame, aruco)
            show.marker(frame, mk, f"wrist 3 {deg:+.0f}")
            if mk is not None:
                face.add(mk)
            if knob.DETECTOR != "net":  # the net knows the cylinder; a black patch halves its peak
                seen = masked(frame, face.marker, aruco["side"], face.n)
        plane = cell.moved(placed(cell, face.n, face.edge))
        guess = knob.nominal_disc(plane)
        got, why = knob.detect(seen, plane, guess, roi=SEARCH_R)
        show.look(frame, plane, guess, got, why, f"look {k + 1}, wrist 3 {deg:+.0f} deg")
        if got is None:
            log.info("wrist 3 %+.0f deg: %s", deg, why)
            continue
        log.info("wrist 3 %+.0f deg: knob at %s mm, %.0f mm from the search's centre", deg,
                 np.round(1000 * got.disc), 1000 * np.linalg.norm(got.disc - guess))  # fmt: skip
        looks.append(got)
        near = [g for g in looks if np.linalg.norm(g.disc - got.disc) <= knob.AGREE]
        if len(near) >= 2:
            disc = np.mean([g.disc for g in near], axis=0)
            spread = max(np.linalg.norm(g.disc - disc) for g in near)
            log.info("the knob: %d looks agree within %.1f mm, at %s mm", len(near),
                     1000 * spread, np.round(1000 * disc))  # fmt: skip
            return knob.Look(disc, got.along, got.distance, got.px, got.view_deg)
    raise DoorError(f"no two looks of the knob agree ({len(looks)} found in {len(views)}): "
                    f"is it within {SEARCH_R * 100:g} cm of the search's centre?")  # fmt: skip


def icp_face(hw, cell: DoorCell, poses: dict, names, speed: float, confirm,
             show: Show) -> tuple[str, Face, np.ndarray]:  # fmt: skip
    """ICP from the depth at ``names`` (merged): ``(the last pose, the face, the fit)``."""
    cad = cabinet.CabinetCad.load(CELL_FILE)
    frames: list[dict] = []
    for name in names:
        confirm(f"to {name}: depth for ICP")
        _to(hw, poses[name], speed, name)
        frames += [hw.rgbd() for _ in range(ICP_FRAMES)]
    show.cloud(frames, "icp")
    cloud = cabinet.voxel_down(np.vstack([cabinet.depth_cloud(f) for f in frames]))
    t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell)
    fitted = cell.moved(t)
    door, _ = cad.door_in_base(cell)
    show.icp(fitted, cloud, rms, frac, cad=np.vstack([cad.body, door]) @ t[:3, :3].T + t[:3, 3])
    log.info("ICP (%s, %d points): rms %.1f mm, inliers %.2f, the cabinet %s; its knob at %s mm",
             "+".join(names), len(cloud), 1000 * rms, frac,
             {k: round(v, 4) for k, v in dt.cabinet_shift(cell, t).items()},
             np.round(1000 * knob.nominal_disc(fitted)))  # fmt: skip
    return names[-1], Face.of(fitted), t


def run(hw, cell: DoorCell, *, poses: dict = POSES, order=("pose3", "pose2"),
        aruco: dict | None = None, icp_poses=ICP_POSES, depth: float = MARKER_DEPTH,
        scale: float = 1.0, end_deg: float = knob.MAX_OPEN, confirm=None,
        show: Show | None = None, find_only: bool = False, near_look: bool = False,
        drift=None, back_deg: float | None = None, watch=None,
        bug_fixes: bool = False) -> dict:  # fmt: skip
    """The whole workflow (the module's doc) on ``hw``. ``aruco``: the face from that marker
    (from ``order``'s poses, the first that sees it), else (``None``) from ICP at
    ``icp_poses``. ``back_deg``, ``watch``: ``open_by_knob``'s (``latch_workflow``);
    ``bug_fixes``: ``open_by_knob``'s (``--bug-fixes``).
    ``confirm(step)``: before each step, may raise to stop. Returns what it found and
    ``open_by_knob``'s result."""
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    show = show or Show()
    ask = confirm or (lambda step: None)

    def confirm(step: str) -> None:
        show.step(step)
        ask(step)

    hw = Shown(hw, show)
    fast = knob.SPEED * scale
    out: dict = {"plane": "aruco" if aruco else "icp"}

    confirm("home, gripper open")
    _to(hw, HOME, fast, "home")
    _check(hw.gripper("open"), "gripper open")

    # 1. the face: ICP's (live1-3), or the marker's from pose3 (pose2)
    if aruco is None:
        name, face, t_icp = icp_face(hw, cell, poses, list(icp_poses), fast, confirm, show)
        out["icp_cabinet"] = {k: round(v, 4) for k, v in dt.cabinet_shift(cell, t_icp).items()}
    else:
        name, mk = first_marker(hw, poses, order, aruco, fast, confirm, show)
        face = Face(depth=depth, below=KNOB_BELOW)
        face.add(mk)
        out["marker_first"] = np.round(mk.centre, 4).tolist()
    out["pose"] = name

    # 2. square to it, wrist 3 round until the knob is seen twice in the same place
    views = square_views(face, flange_cam(hw.rgbd()))
    confirm("home, then square to the face (wrist 4 turned first, at home)")
    _to(hw, HOME, fast, "home")
    knob._path(hw, [knob.wrist_first(views[0])], fast, "wrist 4 at home")
    found = search(hw, cell, face, views, aruco, fast, confirm, show)
    t = placed(cell, face.n, found.disc, disc=True)
    there = cell.moved(t)
    show.knob(found.disc, face.n, found.along)
    show.cabinet(there)
    shift = dt.cabinet_shift(cell, t)
    out["knob"], out["face_n"] = np.round(found.disc, 4).tolist(), np.round(face.n, 4).tolist()
    out["knob_from_cad_mm"] = np.round(1000 * (found.disc - knob.nominal_disc(cell)), 1).tolist()
    out["cabinet"] = {k: round(v, 4) for k, v in shift.items()}
    out["face_tilt_deg"] = round(face.tilt_deg, 2)
    log.info("the cabinet from the CAD: %s; the knob %s mm from the CAD's", out["cabinet"],
             out["knob_from_cad_mm"])  # fmt: skip

    # wrist 3 back to the first look's: the way on starts from the arm's shape there
    _to(hw, views[0], fast, "wrist 3 back")
    if find_only:
        confirm("home (--find-only, wrist 4 last)")
        knob._path(hw, [knob.wrist_first(views[0])], fast, "out of the square look")
        _to(hw, HOME, fast, "home")
        return out

    # 3. straight on to the knob: the cabinet where the face and the knob put it
    out["task"] = knob.open_by_knob(hw, cell, cabinet=t, scale=scale, end_deg=end_deg,
                                    confirm=confirm, seen=show.look_task, drift=drift,
                                    found=found, relook=near_look,
                                    back_deg=back_deg, watch=watch,
                                    fitted=show.hinge_fit, bug_fixes=bug_fixes)  # fmt: skip
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="team_solution.knob_workflow", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's poses (.json)")
    ap.add_argument("--confirm", action="store_true", help="ask before each step")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--open-deg", type=float, default=knob.MAX_OPEN, help="pull the door this far")
    ap.add_argument("--find-only", action="store_true", help="find the knob, then home")
    ap.add_argument("--poses", type=Path, help="poses.json (capture_poses'): poses from it")
    ap.add_argument("--aruco", action="store_true",
                    help="the face from the ArUco marker (default: ICP)")  # fmt: skip
    ap.add_argument("--icp-poses", nargs="+", default=list(ICP_POSES),
                    help="ICP from the depth at these, merged")  # fmt: skip
    ap.add_argument("--order", nargs="+", default=["pose3", "pose2"],
                    help="--aruco: look for the marker from these, in turn")  # fmt: skip
    ap.add_argument(
        "--near-look",
        action="store_true",
        help="the 18 cm square look before the grip (default: straight in)",
    )
    ap.add_argument("--marker-id", type=int, default=ARUCO["id"])
    ap.add_argument("--marker-side", type=float, default=ARUCO["side"],
                    help="the black square's side, m")  # fmt: skip
    ap.add_argument("--marker-dict", default=ARUCO["dict"], help="cv2.aruco's name")
    ap.add_argument("--marker-depth", type=float, default=MARKER_DEPTH,
                    help="m: the marker's face out of the knob's edge")  # fmt: skip
    ap.add_argument("--drift", metavar="FILE", help="knob.py's --drift")
    ap.add_argument("--bug-fixes", action="store_true", help=knob.BUG_FIXES_HELP)
    ap.add_argument("--no-bug-fixes", dest="bug_fixes", action="store_false",
                    help="without them (robot.yaml's run.bug_fixes turns them on)")  # fmt: skip
    ap.add_argument("--params", metavar="FILE",
                    help="the values to change at the robot (default team_solution/robot.yaml, "
                    "not on a sim); none: the code's own")  # fmt: skip
    ap.add_argument("--detector", default="auto", choices=("auto", "net", "opencv"),
                    help="the key cylinder in the image: auto = the centre detector on the "
                         "robot, OpenCV's circle in the sim")  # fmt: skip
    ap.add_argument("--marker-pdf", metavar="FILE", help="write the marker to print (A4), exit")
    return ap


WHERE = ("white margin) and stick it flat on the door's lock-side edge, near the knob,",
         "upright, not on the lock's plate.")  # fmt: skip


def marker_pdf(path, aruco: dict = ARUCO, dpi: int = 300, where=WHERE) -> Path:
    """An A4 page (PDF) with the marker, its black square ``aruco["side"]`` across when printed
    at 100 %, a white margin round it, and what it is: print it, measure the square. ``where``:
    the last lines, where it goes."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    px = lambda mm: int(round(mm / 25.4 * dpi))  # noqa: E731
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, aruco["dict"]))
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    side = px(aruco["side"] * 1000)
    mark = cv2.resize(draw(d, aruco["id"], 600), (side, side), interpolation=cv2.INTER_NEAREST)
    page = Image.new("L", (px(210), px(297)), 255)
    x, y = (page.width - side) // 2, px(60)
    page.paste(Image.fromarray(mark), (x, y))
    pen = ImageDraw.Draw(page)
    m = side // 3  # cut here: the white margin round the black square
    pen.rectangle([x - m, y - m, x + side + m, y + side + m], outline=180, width=2)
    font = ImageFont.load_default(size=px(4))
    for i, line in enumerate([
        f"ArUco {aruco['dict']}, id {aruco['id']}: the black square {aruco['side'] * 1000:g} mm",
        "Print at 100 % (no fit to page). Measure the black square; if it isn't",
        f"{aruco['side'] * 1000:g} mm, pass --marker-side <m>. Cut on the grey line (keep the",
        *where,
    ]):  # fmt: skip
        pen.text((px(20), y + side + m + px(12) + i * px(6)), line, fill=0, font=font)
    path = Path(path)
    page.save(path, resolution=dpi)
    return path


def load_poses(path: Path | None) -> dict:
    if path is None:
        return dict(POSES)
    got = json.loads(Path(path).read_text())
    return {**POSES, **{k: v["goal"] if isinstance(v, dict) else v for k, v in got.items()}}


def main(argv: list[str] | None = None, show: Show | None = None) -> int:
    args = params.parse(parser, argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    aruco = {"dict": args.marker_dict, "id": args.marker_id, "side": args.marker_side}
    if args.marker_pdf:
        logging.info("the marker to print: %s", marker_pdf(args.marker_pdf, aruco))
        return 0
    hw = HardwareClient(args.url)
    knob.choose_detector(hw, args.detector)
    cell = DoorCell.load(args.cell)
    term = dt.Terminal() if sys.stdin.isatty() and args.confirm else None
    try:
        out = run(hw, cell, poses=load_poses(args.poses), order=args.order,
                  aruco=aruco if args.aruco else None, icp_poses=args.icp_poses,
                  near_look=args.near_look, depth=args.marker_depth, scale=args.scale,
                  end_deg=args.open_deg,
                  confirm=term.ask if term else None, show=show, find_only=args.find_only,
                  drift=knob.Drift.load(args.drift) if args.drift else None,
                  bug_fixes=args.bug_fixes)  # fmt: skip
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        if show is not None:
            show.step(f"STOPPED: {err}")
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %s", out)
    if show is not None:
        show.step("done")
    return 0


def tcp_path(joints) -> np.ndarray:
    """The TCP (between the finger pads) along joint waypoints, joint-linear between them."""
    pts = []
    for a, b in zip(joints[:-1], joints[1:], strict=False):
        steps = max(2, int(np.abs(np.subtract(b, a)).max() / np.radians(2)) + 1)
        for s in np.linspace(0, 1, steps):
            t = fk_matrix(np.add(a, s * np.subtract(b, a)))
            pts.append(t[:3, 3] + knob.TCP_Z * t[:3, 2])
    return np.array(pts)


if __name__ == "__main__":
    # `python -m` runs this file as __main__, a second copy: params sets robot.yaml's marker
    # (ARUCO, MARKER_DEPTH) on team_solution.knob_workflow, so run that module's main
    from team_solution import knob_workflow

    sys.exit(knob_workflow.main())
