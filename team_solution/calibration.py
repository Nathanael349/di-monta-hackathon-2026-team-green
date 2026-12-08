"""
Hand-eye calibration of the D455 with a printed ChArUco board (OpenCV).

The server sends ``extrinsics`` with every frame (the organisers' hand-eye result, or ``None``).
This module computes our own, to check theirs or to use when there is none:

* wrist camera (eye-in-hand): ``T_flange_cam``, so ``T_base_cam = T_base_flange @ T_flange_cam``
* static camera (eye-to-hand): ``T_base_cam``

Same convention as ``frame["extrinsics"]``, so ``geometry.camera_to_base`` works unchanged after
``use_hand_eye(frame, result)``. The workflow (board, capture, solve, check) is in
``docs/calibration.md``; the command line is ``python -m team_solution.calibrate``.

The colour intrinsics are the D455's factory calibration, sent with each frame; we use them as
they are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from team_solution.geometry import (
    matrix_to_posture,
    matrix_to_rotvec,
    posture_to_matrix,
    rotvec_to_matrix,
)


@dataclass(frozen=True)
class Board:
    """A ChArUco board. ``square`` and ``marker`` in metres, as MEASURED on the print."""

    cols: int = 7
    rows: int = 5
    square: float = 0.035
    marker: float = 0.026
    dictionary: str = "DICT_5X5_100"

    def cv(self) -> cv2.aruco.CharucoBoard:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard((self.cols, self.rows), self.square, self.marker, d)

    def image(self, dpi: int = 300, margin_mm: float = 10.0) -> np.ndarray:
        """Grey image to print at ``dpi``, 100 % scale ("actual size"), not "fit to page"."""
        px_per_m = dpi / 0.0254
        w = round(self.cols * self.square * px_per_m)
        h = round(self.rows * self.square * px_per_m)
        m = round(margin_mm / 1000 * px_per_m)
        return self.cv().generateImage((w + 2 * m, h + 2 * m), marginSize=m)

    def center(self) -> np.ndarray:
        """Board centre in the board frame (origin at a corner, z = 0 on the board)."""
        return np.array([self.cols * self.square / 2, self.rows * self.square / 2, 0.0])


# ---------------------------------------------------------------- detection


def camera_matrix(intrinsics: dict) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(
        [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ],
        float,
    )
    return k, np.asarray(intrinsics.get("distortion") or [0.0] * 5, float)


def detect_board(color: np.ndarray, intrinsics: dict, board: Board, min_corners: int = 8):
    """
    Board pose in the camera frame from one RGB image.

    Returns ``(T_cam_board 4x4, info)`` or ``(None, info)``; ``info`` has ``corners`` (found),
    ``reproj_px`` (RMS reprojection error) and ``why`` when it failed.
    """
    grey = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY) if color.ndim == 3 else color
    cv_board = board.cv()
    corners, ids, _, _ = cv2.aruco.CharucoDetector(cv_board).detectBoard(grey)
    n = 0 if ids is None else len(ids)
    if n < min_corners:
        return None, {"corners": n, "why": f"only {n} board corners found (need {min_corners})"}
    obj, img = cv_board.matchImagePoints(corners, ids)
    k, dist = camera_matrix(intrinsics)
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None, {"corners": n, "why": "solvePnP failed"}
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, k, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, 1))))
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(rvec)[0]
    t[:3, 3] = tvec.ravel()
    return t, {"corners": n, "reproj_px": err}


MIN_DEPTH = 0.5  # m, D455 depth minimum range (with margin)


def depth_check(frame: dict, t_cam_board: np.ndarray, board: Board) -> float | None:
    """Depth image at the board centre minus the board pose's distance there (m), or None."""
    from team_solution.geometry import depth_at

    p = t_cam_board[:3, :3] @ board.center() + t_cam_board[:3, 3]
    if p[2] < MIN_DEPTH:
        return None  # the D455 measures no reliable depth this close
    i = frame["intrinsics"]
    u, v = i["fx"] * p[0] / p[2] + i["cx"], i["fy"] * p[1] / p[2] + i["cy"]
    if not (0 <= u < i["width"] and 0 <= v < i["height"]):
        return None
    z = depth_at(frame["depth"], frame["depth_scale"], int(u), int(v))
    return None if z is None else z - float(p[2])


# ---------------------------------------------------------------- solving

METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def solve_hand_eye(t_base_flange: list, t_cam_board: list, mount: str = "wrist") -> dict:
    """
    Hand-eye from >= 3 views (use 12-20, with rotations about different axes).

    Tries every OpenCV method and keeps the one whose board pose in the fixed frame (base for
    a wrist camera, flange for a static one) varies least across the views. Returns
    ``{"extrinsics", "mount", "method", "views", "spread_mm", "spread_deg", "methods"}``.
    """
    if len(t_base_flange) != len(t_cam_board) or len(t_cam_board) < 3:
        raise ValueError("need >= 3 views, one robot pose per board pose")
    if mount not in ("wrist", "static"):
        raise ValueError(f"unknown camera mount {mount!r}")
    a = [np.asarray(t, float) for t in t_base_flange]
    if mount == "static":  # eye-to-hand: the same solver with base -> flange inverted
        a = [np.linalg.inv(t) for t in a]
    b = [np.asarray(t, float) for t in t_cam_board]

    results = {}
    for name, method in METHODS.items():
        try:
            r, t = cv2.calibrateHandEye(
                [x[:3, :3] for x in a],
                [x[:3, 3] for x in a],
                [x[:3, :3] for x in b],
                [x[:3, 3] for x in b],
                method=method,
            )
        except cv2.error:
            continue
        x = np.eye(4)
        x[:3, :3], x[:3, 3] = r, t.ravel()
        if not np.all(np.isfinite(x)):
            continue
        results[name] = (x, *_spread([ai @ x @ bi for ai, bi in zip(a, b, strict=True)]))
    if not results:
        raise ValueError("no hand-eye method converged: views too similar?")
    best = min(results, key=lambda m: results[m][1] + results[m][2])  # mm + deg
    x, mm, deg = results[best]
    err_mm, err_deg = _errors([ai @ x @ bi for ai, bi in zip(a, b, strict=True)])
    return {
        "extrinsics": x.tolist(),
        "mount": mount,
        "method": best,
        "views": len(b),
        "spread_mm": mm,
        "spread_deg": deg,
        "rms_mm": float(np.sqrt(np.mean(err_mm**2))),
        "rms_deg": float(np.sqrt(np.mean(err_deg**2))),
        "errors": list(zip(err_mm.tolist(), err_deg.tolist(), strict=True)),
        "methods": {m: {"spread_mm": r[1], "spread_deg": r[2]} for m, r in results.items()},
    }


def _errors(poses) -> tuple[np.ndarray, np.ndarray]:
    """Per view: how far its should-be-identical pose is from the mean, in mm and deg."""
    p = np.array([t[:3, 3] for t in poses])
    u, _, vt = np.linalg.svd(sum(t[:3, :3] for t in poses))  # chordal mean rotation
    r_mean = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    deg = [np.degrees(np.linalg.norm(matrix_to_rotvec(r_mean.T @ t[:3, :3]))) for t in poses]
    return np.linalg.norm(p - p.mean(axis=0), axis=1) * 1000, np.array(deg)


def _spread(poses) -> tuple[float, float]:
    """Max position (mm) and angle (deg) of should-be-identical poses from their mean."""
    mm, deg = _errors(poses)
    return float(mm.max()), float(deg.max())


def compare(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Difference of two transforms: translation (mm) and rotation (deg)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.linalg.inv(x) @ y
    return float(np.linalg.norm(x[:3, 3] - y[:3, 3]) * 1000), float(
        np.degrees(np.linalg.norm(matrix_to_rotvec(d[:3, :3])))
    )


# ---------------------------------------------------------------- views and files


def solve_frames(frames: list[dict], board: Board, reject: bool = True) -> tuple[dict, list[dict]]:
    """
    Detect the board in every frame, solve. Returns ``(result, per-frame report)``.

    With ``reject``, drops the worst view while it is clearly worse than the others (blur,
    captured while moving, glare), at most 30 % of the views, and solves again.
    """
    poses_robot, poses_board, names, report = [], [], [], []
    mounts = {f.get("camera_mount") or "wrist" for f in frames}
    if len(mounts) > 1:
        raise ValueError(f"frames from different camera mounts: {mounts}")
    for i, f in enumerate(frames):
        t, info = detect_board(f["color"], f["intrinsics"], board)
        info["frame"] = f.get("name", i)
        if t is not None:
            info["depth_minus_pose_mm"] = (d * 1000) if (d := depth_check(f, t, board)) else None
            poses_robot.append(posture_to_matrix(f["flange_posture"]))
            poses_board.append(t)
            names.append(info["frame"])
        report.append(info)
    mount = mounts.pop()
    result = solve_hand_eye(poses_robot, poses_board, mount)
    dropped = []
    while reject and len(names) > max(8, 0.7 * (len(names) + len(dropped))):
        err = np.array(result["errors"])
        worst = int(
            np.argmax(
                err[:, 0] / max(np.median(err[:, 0]), 0.5)
                + err[:, 1] / max(np.median(err[:, 1]), 0.05)
            )
        )
        mm, deg = err[worst]
        if mm <= max(2.0, 3 * np.median(err[:, 0])) and deg <= max(0.4, 3 * np.median(err[:, 1])):
            break
        dropped.append({"frame": names[worst], "mm": float(mm), "deg": float(deg)})
        for lst in (poses_robot, poses_board, names):
            del lst[worst]
        result = solve_hand_eye(poses_robot, poses_board, mount)
    result["dropped"] = dropped
    result["used"] = names
    server = [f.get("extrinsics") for f in frames if f.get("extrinsics") is not None]
    if server:
        mm, deg = compare(server[0], result["extrinsics"])
        result["vs_server"] = {"mm": mm, "deg": deg}
    result["board"] = board.__dict__
    return result, report


def save(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2) + "\n")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def use_hand_eye(frame: dict, result: dict | str | Path) -> dict:
    """``frame`` with our hand-eye result as ``extrinsics``, for ``geometry.camera_to_base``."""
    result = load(result) if isinstance(result, (str, Path)) else result
    mount = frame.get("camera_mount") or "wrist"
    if result["mount"] != mount:
        raise ValueError(f"calibrated for a {result['mount']} camera, frame is {mount}")
    return {**frame, "extrinsics": result["extrinsics"]}


def pivot_views(
    posture, distance: float, angle_deg: float = 20.0, shift: float = 0.04
) -> list[list[float]]:
    """
    TCP postures that keep looking at the point ``distance`` ahead of the tool (along tool z):
    tilts about tool x and y (+-angle, and diagonals), turns about z, and a few shifts.
    Varied rotation axes are what hand-eye needs; translation alone tells it nothing.
    """
    t0 = posture_to_matrix(posture)
    pivot = np.eye(4)
    pivot[2, 3] = distance  # tool frame -> pivot point
    a = np.radians(angle_deg)
    rots = [
        (a, 0, 0), (-a, 0, 0), (0, a, 0), (0, -a, 0),
        (a, a, 0), (-a, -a, 0), (a, -a, 0), (-a, a, 0),
        (0, 0, 2 * a), (0, 0, -2 * a), (a, 0, 2 * a), (-a, 0, -2 * a),
    ]  # fmt: skip
    views = [list(posture)]
    for rv in rots:
        r = np.eye(4)
        r[:3, :3] = rotvec_to_matrix(rv)
        views.append(matrix_to_posture(t0 @ pivot @ r @ np.linalg.inv(pivot)))
    for dx, dy in ((shift, 0), (-shift, 0), (0, shift), (0, -shift)):
        t = t0.copy()
        t[:3, 3] += t0[:3, :3] @ np.array([dx, dy, 0.0])
        views.append(matrix_to_posture(t))
    return views


def render_board(
    board: Board, intrinsics: dict, t_cam_board: np.ndarray, background: int = 90
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic RGB + depth (mm) of the board seen from ``t_cam_board``: for tests and --sim."""
    ppm, margin = 4000.0, 40  # board image: 4 px per mm, 10 mm white margin
    img = board.cv().generateImage(
        (round(board.cols * board.square * ppm) + 2 * margin,
         round(board.rows * board.square * ppm) + 2 * margin),
        marginSize=margin,
    )  # fmt: skip
    k, _ = camera_matrix(intrinsics)
    w, h = intrinsics["width"], intrinsics["height"]
    o = (0.5 - margin) / ppm  # pixel centres
    px_to_m = np.array([[1 / ppm, 0, o], [0, 1 / ppm, o], [0, 0, 1]])
    r, t = t_cam_board[:3, :3], t_cam_board[:3, 3]
    hom = k @ np.column_stack([r[:, 0], r[:, 1], t]) @ px_to_m
    grey = cv2.warpPerspective(img, hom, (w, h), flags=cv2.INTER_AREA, borderValue=background)
    color = np.repeat(grey[:, :, None], 3, axis=2)
    # depth of the board plane at every pixel: z = (n . t) / (n . K^-1 [u v 1])
    n = r[:, 2]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.linalg.inv(k) @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
    z = (n @ t) / (n @ rays)
    depth = np.where(z > 0, z * 1000, 0).reshape(h, w)
    return color, np.clip(depth, 0, 65535).astype(np.uint16)
