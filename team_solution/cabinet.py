"""
Where the cabinet and its door are, from the D455's depth: the CAD fitted to the point cloud.

    cloud = depth_cloud(hw.rgbd())                       # points in the base frame (m)
    t = fit_cabinet(cloud, cad, t0)                      # ICP: real cabinet = t @ CAD placement
    deg = fit_door_angle(cloud, cad, cell.moved(t))     # the door's hinge angle

Only numpy and scipy: it runs on the hardware PC as on the desk. ``cad`` is the cabinet's CAD
(``models/``) sampled into points with normals, placed as in ``door_cell.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from team_solution.geometry import fk_matrix, matrix_to_rotvec, posture_to_matrix, rotvec_to_matrix
from team_solution.scene import CAD_DIR, read_stl

ROOT = Path(__file__).resolve().parents[1]
HAND_EYE = ROOT / "data/hand_eye.json"  # our calibration (make calib), when the server has none
SPACING = 0.006  # m between CAD sample points
VOXEL = 0.006  # m: the cloud thinned to one point per voxel
MIN_DEPTH = 0.3  # m: the D455 measures nothing nearer (~0.4 m); what is there is noise
MAX_DEPTH = 2.5  # m: further is not the cell (slot 9.12: 2-8 % of readings, up to 65 m)
STARTS_YAW = (-8, -4, 0, 4, 8)  # deg: where the cabinet ICP starts from, turned ...
STARTS_OUT = (-0.08, 0.0, 0.08)  # m: ... and moved out of its front
DOOR_MIDDLE = np.array([0.3025, 1.075, 0.1147])  # door frame: the middle of its front


# ---------------------------------------------------------------- the CAD


def sample(tris: np.ndarray, spacing: float = SPACING, seed: int = 0):
    """Points spread evenly over the triangles' surface, with the face normals."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    keep = area > 1e-12
    a, b, c, cross, area = a[keep], b[keep], c[keep], cross[keep], area[keep]
    rng = np.random.default_rng(seed)
    count = rng.poisson(area / spacing**2)
    idx = np.repeat(np.arange(len(area)), count)
    r1, r2 = rng.random((2, len(idx)))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    pts = a[idx] + r1[:, None] * (b - a)[idx] + r2[:, None] * (c - a)[idx]
    nrm = cross[idx] / np.linalg.norm(cross[idx], axis=1, keepdims=True)
    return pts, nrm


@dataclass
class CabinetCad:
    """The cabinet's CAD as points with normals, in the base frame, placed as the CAD says."""

    body: np.ndarray  # (n, 3) the machine body
    body_n: np.ndarray
    door: np.ndarray  # (m, 3) the door with its knob, in the door frame (see DoorCell)
    door_n: np.ndarray

    @classmethod
    def load(cls, cell_file: str | Path) -> CabinetCad:
        raw = json.loads(Path(cell_file).read_text())["cad"]
        rot, pos = np.asarray(raw["body_rot"]), np.asarray(raw["body_pos"])
        body, body_n = sample(read_stl(CAD_DIR / raw["body"]) * raw["scale"])
        door, door_n = sample(read_stl(CAD_DIR / raw["door"]) * raw["scale"], seed=1)
        return cls(body @ rot.T + pos, body_n @ rot.T, door + raw["door_offset"], door_n)

    def door_in_base(self, cell, deg: float = 0.0):
        p, r = cell.door_frame(deg)
        return self.door @ r.T + p, self.door_n @ r.T


def cKDTree(points):  # noqa: N802 (scipy's name)
    """scipy's, imported when first needed: the camera helpers below run without scipy (the ROS
    container, which plans the knob task, has none)."""
    from scipy import spatial

    return spatial.cKDTree(points)


# ---------------------------------------------------------------- the camera


# our hand-eye calibration of the wrist D455 (OpenCV camera frame: x right, y down,
# z forward), the last resort when neither the server nor data/hand_eye.json has one. The same as
# mujoco_cell.world.T_FLANGE_CAM (a test checks)
# slot 10.12.: ChArUco 24 mm (printed at 96 %), 18 views, 0.79 px rms bundle-adjusted
# (data/session_20261210). The 8.12. one before it was 7.8 deg off. mujoco_cell.world: the same
CALIBRATED_T_FLANGE_CAM = np.array(
    [
        [-0.01459, -0.99973, -0.01826, -0.07482],
        [0.99989, -0.01458, -0.00056, 0.01122],
        [0.00029, -0.01826, 0.99983, 0.01286],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def flange_cam(frame: dict) -> np.ndarray:
    """``T_flange_cam`` (4x4): the frame's ``extrinsics``; when the server has none, our
    calibration in ``data/hand_eye.json``, else ``CALIBRATED_T_FLANGE_CAM`` (logged)."""
    return hand_eye_source(frame)[0]


def hand_eye_source(frame: dict) -> tuple[np.ndarray, str]:
    """``(T_flange_cam, where it came from)``: see ``flange_cam``."""
    if frame.get("extrinsics") is not None:
        return np.asarray(frame["extrinsics"], float), "the server (extrinsics)"
    if HAND_EYE.exists():
        return np.asarray(json.loads(HAND_EYE.read_text())["extrinsics"], float), str(HAND_EYE)
    return CALIBRATED_T_FLANGE_CAM.copy(), "our slot-10.12 calibration (cabinet.py)"


def frame_flange(frame: dict) -> np.ndarray:
    """The flange (4x4, base frame) when the frame was taken: the server's ``flange_posture``,
    or, if a server doesn't send it, our kinematics from the frame's ``joints`` (a few mm off)."""
    if frame.get("flange_posture") is not None:
        return posture_to_matrix(frame["flange_posture"])
    return fk_matrix(frame["joints"])


def depth_cloud(frame: dict, stride: int = 2, t_flange_cam=None) -> np.ndarray:
    """The frame's depth as points in the base frame (m), thinned to one per ``VOXEL``."""
    k = frame["intrinsics"]
    z = frame["depth"][::stride, ::stride].astype(float) * frame["depth_scale"]
    v, u = np.nonzero((z > MIN_DEPTH) & (z < MAX_DEPTH))  # nearer: noise (the gripper)
    z = z[v, u]
    u, v = u * stride, v * stride
    cam = np.column_stack([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z])
    t = flange_cam(frame) if t_flange_cam is None else np.asarray(t_flange_cam, float)
    if frame.get("camera_mount", "wrist") == "wrist":
        t = frame_flange(frame) @ t
    return voxel_down(cam @ t[:3, :3].T + t[:3, 3])


def voxel_down(pts: np.ndarray, size: float = VOXEL) -> np.ndarray:
    keys = np.floor(pts / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(first)]


def crop(pts: np.ndarray, lo, hi) -> np.ndarray:
    return pts[np.all((pts >= lo) & (pts <= hi), axis=1)]


# ---------------------------------------------------------------- fitting


def icp(
    scene,
    model,
    model_n,
    t0,
    steps=(0.05, 0.02, 0.01, 0.005),
    iterations=15,
    damping=1.0,
    tree=None,
    planar=False,
    along=None,
):
    """
    Point-to-plane ICP: ``t`` (4x4) such that ``t`` applied to the model fits ``scene``, from
    ``t0``. Pairs further apart than each of ``steps`` (m) are left out, coarse to fine.
    ``damping`` keeps directions the scene doesn't pin down (a flat face slides) near ``t0``.
    Returns ``(t, rms of the inliers, inlier fraction)``. ``tree``: ``cKDTree(model)``, if built.
    ``planar``: only turn about the vertical and move horizontally (the cabinet stands on the
    floor): a close view of the flat door can't then tilt or lift it.
    """
    free = [2, 3, 4] if planar else list(range(6))
    tree = cKDTree(model) if tree is None else tree
    a = np.linalg.inv(t0)  # scene -> model
    rms, frac = np.inf, 0.0
    for dmax in steps:
        for _ in range(iterations):
            p = scene @ a[:3, :3].T + a[:3, 3]
            dist, i = tree.query(p, distance_upper_bound=dmax)
            ok = np.isfinite(dist)
            if ok.sum() < 30:
                raise ValueError(f"ICP: only {ok.sum()} points within {dmax} m of the CAD")
            p, q, n = p[ok], model[i[ok]], model_n[i[ok]]
            r = np.einsum("ij,ij->i", p - q, n)
            j = np.column_stack([np.cross(p, n), n])  # d r / d (rotation, translation)
            x = np.zeros(6)
            if along is not None:
                j = np.column_stack([j[:, 2], j[:, 3:] @ along])
                step = -np.linalg.solve(j.T @ j + damping * np.eye(2), j.T @ r)
                x[2], x[3:] = step[0], step[1] * along
            else:
                j = j[:, free]
                h = j.T @ j + damping * np.eye(len(free))
                x[free] = -np.linalg.solve(h, j.T @ r)
            da = np.eye(4)
            da[:3, :3], da[:3, 3] = rotvec_to_matrix(x[:3]), x[3:]
            a = da @ a
            rms, frac = float(np.sqrt(np.mean(r**2))), float(ok.mean())
            if np.linalg.norm(x) < 1e-6:
                break
    return np.linalg.inv(a), rms, frac


def fit_cabinet(cloud, cad: CabinetCad, cell, t0=None, near=None, radius: float = 0.3,
                guess=None, wide: bool = False, planar: bool = False,
                along=None):  # fmt: skip
    """
    The cabinet's pose correction ``t`` (real = ``t`` @ CAD placement) from a cloud of the door
    shut, with ``(rms, inlier fraction)``. Without ``t0``: ICP from several starts around
    ``guess`` (4x4, None: the CAD's pose), turned up to +-8 deg, 8 cm nearer and further, the
    best kept; it finds a cabinet up to about 10 cm and 8 deg from the guess. ``wide``: starts
    up to +-30 deg and +-30 cm (slower), for a cell further from the CAD. ``near``: fit only
    within ``radius`` of this point (base frame), for a close view, from ``t0``. ``planar``:
    see ``icp``; for a camera close to the door, which sees little more than its flat front.
    """
    door, door_n = cad.door_in_base(cell)
    model, model_n = np.vstack([cad.body, door]), np.vstack([cad.body_n, door_n])
    if t0 is None:
        g = np.eye(4) if guess is None else np.asarray(guess, float)
        scene = _around(cloud, model, g, margin=0.5 if wide else 0.2)
        if len(scene) < 100:
            raise ValueError(f"only {len(scene)} depth points where the cabinet should be: "
                             "does the camera see it? (--guess, --wide)")  # fmt: skip
        some = scene[np.random.default_rng(0).permutation(len(scene))[:5000]]
        centre, out = (
            g[:3, :3] @ cell.door_point(DOOR_MIDDLE) + g[:3, 3],
            g[:3, :3] @ cell.door_frame(0.0)[1][:, 2],
        )
        side = np.cross([0.0, 0.0, 1.0], out)
        if wide:
            shifts = [
                out * a + side * b
                for a in (-0.3, -0.15, 0, 0.15, 0.3)
                for b in (-0.3, -0.15, 0, 0.15, 0.3)
            ]
            yaws = np.arange(-30, 31, 7.5)
        else:
            shifts, yaws = [out * d for d in STARTS_OUT], STARTS_YAW
        tree = cKDTree(model)
        fits = []
        for yaw in yaws:
            for d in shifts:
                try:
                    fits.append(icp(some, model, model_n, _turned(centre, yaw, d) @ g,
                                    (0.05, 0.02, 0.01), 8, tree=tree, planar=planar))  # fmt: skip
                except ValueError:  # a start off the cabinet: the others decide
                    pass
        if not fits:
            raise ValueError("ICP: no start reached the cabinet (--guess, --wide)")
        # the starts that cover the cloud about as well as the best, refined; a close view of
        # the flat door fits about as well slid along it: then the least moved from the guess
        top = max(f[2] for f in fits)
        done = [icp(scene, model, model_n, f[0], (0.01, 0.005), tree=tree, planar=planar)
                for f in fits if f[2] >= top - 0.02]  # fmt: skip
        least = min(f[1] for f in done)

        def moved(f) -> float:
            d = np.linalg.inv(g) @ f[0]
            return np.linalg.norm(d[:3, 3]) + 0.5 * np.linalg.norm(matrix_to_rotvec(d[:3, :3]))

        return min((f for f in done if f[1] <= least + 0.0005), key=moved)
    scene = _around(cloud, model, t0, margin=0.15)
    if near is not None:
        near_model = (model @ t0[:3, :3].T + t0[:3, 3]) - near
        keep = np.linalg.norm(near_model, axis=1) < radius + 0.05
        model, model_n = model[keep], model_n[keep]
        scene = scene[np.linalg.norm(scene - near, axis=1) < radius]
    return icp(scene, model, model_n, t0, planar=planar, along=along)


def _turned(centre, yaw_deg: float, shift) -> np.ndarray:
    """4x4: turned ``yaw_deg`` about the vertical through ``centre``, then moved by ``shift``."""
    t = np.eye(4)
    t[:3, :3] = rotvec_to_matrix([0.0, 0.0, np.radians(yaw_deg)])
    t[:3, 3] = centre + shift - t[:3, :3] @ centre
    return t


def fit_door_angle(cloud, cad: CabinetCad, cell, lo=0.0, hi=60.0) -> tuple[float, float]:
    """
    The door's angle (deg) about its hinge in ``cell`` (corrected by ``fit_cabinet``): the angle
    at which the door's CAD covers the most of the cloud. Returns ``(deg, inlier fraction)``.
    """
    tree = cKDTree(cad.door)
    swept = np.vstack([cad.door_in_base(cell, a)[0] for a in np.linspace(lo, hi, 5)])
    scene = _around(cloud, swept, np.eye(4), margin=0.1)  # where the door can be
    tol = 0.008

    def score(deg: float) -> float:
        p, r = cell.door_frame(deg)
        dist, _ = tree.query((scene - p) @ r, distance_upper_bound=tol)
        d = np.minimum(dist, tol)
        return float(np.sum(1 - (d / tol) ** 2))  # inliers, the closer the more

    grid = np.arange(lo, hi + 1e-9, 0.5)
    best = grid[np.argmax([score(g) for g in grid])]
    fine = np.arange(best - 0.5, best + 0.5001, 0.05)
    scores = [score(g) for g in fine]
    deg = float(fine[int(np.argmax(scores))])
    p, r = cell.door_frame(deg)
    dist, _ = tree.query((scene - p) @ r, distance_upper_bound=tol)
    on_door = np.isfinite(dist).sum()
    if on_door < 200:
        raise ValueError(f"door angle: only {on_door} points on the door")
    return deg, float(on_door / len(scene))


def _around(cloud, model, t, margin: float):
    """The cloud within ``margin`` of the model's bounding box (moved by ``t``), above the floor
    and the table's top."""
    m = model @ t[:3, :3].T + t[:3, 3]
    lo, hi = m.min(0) - margin, m.max(0) + margin
    lo[2] = max(lo[2], m.min(0)[2] + 0.02)  # not the floor
    return crop(cloud, lo, hi)
