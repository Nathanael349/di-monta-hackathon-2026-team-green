"""
The knob's side face (the door's lock-side edge and the panel flush with it) as a plane, and a
rough knob pose on it, from the wrist D455 at a few poses. The arm goes through the poses of the
14.12. captures (``data/captures/20261214-101113-live``: the camera 0.9 m from the face, at three
heights), takes RGB-D frames at each, then fits:

    python -m team_solution.side_plane --url http://localhost:8080            # move + fit
    python -m team_solution.side_plane --url http://localhost:8080 --scale 0.5
    python -m team_solution.side_plane --replay data/captures/20261214-101113-live   # no robot

(``make side-plane`` / ``make side-plane-view`` for RViz.) The moves are ``capture_poses``':
each asks first (Enter = go), ``--scale`` of the door task's speed (0.1, 0.5, then 1), joint
moves NOT collision-checked; the first from wherever the arm is.

Per pose (the frames' median depth, in the base frame): the side face's pixels (their normals
within 25 deg of the face's), a RANSAC plane through them (4 mm). Where to look for the knob:
within ``SEARCH_R`` of the ArUco marker's centre when it is seen; else (``--no-aruco``, or no
marker) in a box (``ICP_BOX``, across x up) round the knob of the cabinet's CAD fitted to the
depth by ICP (``cabinet.fit_cabinet``; it also gives the face's normal). ICP is good to ~2 mm
out of the face but slides along it (14.12.: its knob 3-9 cm too high), so it only says where to
look. There, every blob 8-60 mm proud of the plane is a candidate; ``KNOB_GATE`` rejects those
not the knob's size (a hand, a cable, a label: too big, too flat, too small), and of the rest the
one nearest the search's centre is the knob, else none (rather than a wrong one). Its axis: the
plane's normal; its foot: where the axis meets the plane (below the blob's front); its bar: the
blob's long direction in the plane. The poses together: the mean plane, the knob's foot on it,
the spread between the poses.

    python -m team_solution.side_plane --replay data/captures/20261214-101113-live --no-aruco

The ArUco marker (``--marker-dict``/``--marker-id``) also checks the depth: its normal from
colour alone against the plane's, and the side that makes its colour-only distance agree with
the depth's (the printed side if the depth's scale is right).

It writes ``<out>/side_plane.json`` (the numbers), ``<out>/side_plane.png`` (each pose: green
the plane's points, yellow the knob's, magenta the marker, red the knob's foot, blue its front;
the ICP box cyan, ICP's knob a magenta cross, candidates green rings / red crosses)
and ``<out>/side_plane_clouds.json`` (thinned depth per pose, for ``plane_view`` in RViz).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np

from team_solution import cabinet
from team_solution.capture_poses import run as capture_run
from team_solution.door import SPEED, DoorError
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/captures"
# 14.12., freedrive, saved by d455_view (rad): the camera 0.9 m off the face, 0.74-0.98 m high
POSES = {
    "live1": [0.4008849859237671, -1.1245289903930207, 1.0726006666766565,
              -0.47576196611437993, -0.16290837923158819, 2.0023834705352783],
    "live2": [0.40077686309814453, -1.1129235488227387, 0.9472058455096644,
              -0.3619377178004761, -0.1629427115069788, 2.0023422241210938],
    "live3": [0.4009871780872345, -1.112478957777359, 1.2802694479571741,
              -0.6949368280223389, -0.16277867952455694, 2.0017993450164795],
}  # fmt: skip
ORDER = ["live1", "live2", "live3"]
MARKER = {"dict": "DICT_5X5_100", "id": 0}  # the one taped on the face on 14.12. (~80 mm)
MAX_DEPTH = 1.6  # m: farther is not the face
FACE_DEG = 25.0  # deg: a pixel's normal this close to the face's is on it
NORMAL_STEP = 6  # px: the normals from neighbours this far apart
PLANE_TOL = 0.004  # m: RANSAC inlier distance
RANSAC_ITERS = 2000
RANSAC_POINTS = 40000  # the face's points thinned to this many (memory, speed)
PROUD = (0.008, 0.060)  # m in front of the plane: the knob
SEARCH_R = 0.20  # m: the knob within this of the marker's centre
BLOB_MIN_PX = 30  # px: smaller blobs proud of the face are noise, not candidates
# the knob, as the depth sees it (14.12.: 29 mm out, ~22-50 mm across, ~95-110 mm long; the
# D455 bloats edges): a blob outside these isn't it (a hand, a cable, a label, the gripper)
KNOB_GATE = {"px": 150, "out": (0.015, 0.045), "across": (0.012, 0.065),
             "long": (0.035, 0.140)}  # fmt: skip
# no marker: the search round ICP's knob, across and up (m); ICP slides up the flat face
ICP_BOX = (0.08, 0.15)
PRIOR_FACE_R = 0.35  # m: the face's points within this of the prior's knob
CAD_VOXEL = 0.015  # m: ICP's CAD points for RViz
CLOUD_POINTS = 6000  # per pose, for RViz
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- frames


def load_frames(folder: Path) -> list[dict]:
    """The frames ``capture_poses.record`` wrote to ``folder`` (``*_meta.json`` + PNGs)."""
    from PIL import Image

    frames = []
    for meta_file in sorted(Path(folder).glob("*_meta.json")):
        stem = str(meta_file)[: -len("_meta.json")]
        f = json.loads(meta_file.read_text())
        f["color"] = np.asarray(Image.open(f"{stem}_color.png"))[..., :3]
        f["depth"] = np.asarray(Image.open(f"{stem}_depth.png"))
        frames.append(f)
    if not frames:
        raise ValueError(f"no frames (*_meta.json, _color.png, _depth.png) in {folder}")
    return frames


def view_points(frames: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """The frames' median depth (0 = none) as points in the base frame (HxWx3, NaN where none),
    the base <- camera transform, the intrinsics."""
    f0 = frames[0]
    stack = np.stack([np.asarray(f["depth"], np.float32) for f in frames])
    stack[stack == 0] = np.nan
    valid = np.isfinite(stack).any(0)
    z = np.full(valid.shape, np.nan, np.float32)
    z[valid] = np.nanmedian(stack[:, valid], 0) * float(f0["depth_scale"])
    z[(z > MAX_DEPTH) | (z < cabinet.MIN_DEPTH)] = np.nan
    k = f0["intrinsics"]
    v, u = np.indices(z.shape, dtype=np.float32)
    cam = np.dstack([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z])
    t_bc = cabinet.frame_flange(f0) @ cabinet.flange_cam(f0)
    return cam @ t_bc[:3, :3].T.astype(np.float32) + t_bc[:3, 3].astype(np.float32), t_bc, k


def normals(p: np.ndarray, s: int = NORMAL_STEP) -> np.ndarray:
    dx = p[s:-s, 2 * s :] - p[s:-s, : -2 * s]
    dy = p[2 * s :, s:-s] - p[: -2 * s, s:-s]
    n = np.cross(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.pad(n, ((s, s), (s, s), (0, 0)), constant_values=np.nan)


# ---------------------------------------------------------------- fitting


def lsq_plane(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and unit normal: the 3x3 covariance's smallest eigenvector (never an N x N SVD)."""
    c = x.mean(0)
    return c, np.linalg.eigh(np.cov((x - c).T))[1][:, 0]


def ransac_plane(x: np.ndarray, tol: float = PLANE_TOL, iters: int = RANSAC_ITERS):
    """``(normal, point, inlier mask, rms)`` of the plane most of ``x`` lies on."""
    x = np.asarray(x, float)
    if len(x) < 3:
        raise ValueError("fewer than 3 points for a plane")
    best_n, best = -1, None
    for _ in range(iters):
        a, b, c = x[rng.integers(0, len(x), 3)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        cnt = int(np.count_nonzero(np.abs((x - a) @ n) < tol))
        if cnt > best_n:
            best_n, best = cnt, (a, n)
    c, n = best
    inl = np.abs((x - c) @ n) < tol
    for _ in range(3):
        c, n = lsq_plane(x[inl])
        inl = np.abs((x - c) @ n) < tol
    r = (x[inl] - c) @ n
    return n, c, inl, float(np.sqrt(np.mean(r**2)))


def thin(x: np.ndarray, m: int) -> np.ndarray:
    return x if len(x) <= m else x[rng.choice(len(x), m, replace=False)]


def find_marker(color: np.ndarray, k: dict, marker: dict) -> dict | None:
    """The marker's corners (px) and, from colour alone, its pose for a side of 1 m (camera
    frame): the normal is right whatever the side, the position scales with it."""
    import cv2

    gray = cv2.cvtColor(np.ascontiguousarray(color), cv2.COLOR_RGB2GRAY)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, marker["dict"]))
    if hasattr(cv2.aruco, "ArucoDetector"):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(gray)
    else:  # OpenCV 4.6 (the ROS image)
        p = cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=p)
    if ids is None:
        return None
    hit = [c[0] for c, i in zip(corners, ids.ravel(), strict=True) if i == marker["id"]]
    if not hit:
        return None
    px = np.asarray(hit[0], np.float64)
    kk = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
    dist = np.asarray(k.get("distortion") or [0.0] * 5, np.float64)
    obj = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]])
    _, rv, tv = cv2.solvePnP(obj, px, kk, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    rep = cv2.projectPoints(obj, rv, tv, kk, dist)[0].reshape(-1, 2)
    return {"px": px, "r_cm": cv2.Rodrigues(rv)[0], "t_unit": tv.ravel(),
            "reproj_px": float(np.sqrt(((rep - px) ** 2).sum(1).mean()))}  # fmt: skip


def _ray_on_plane(uv, k, t_bc, n, c) -> np.ndarray:
    r = t_bc[:3, :3] @ np.array([(uv[0] - k["cx"]) / k["fx"], (uv[1] - k["cy"]) / k["fy"], 1.0])
    o = t_bc[:3, 3]
    return o + r * ((c - o) @ n) / (r @ n)


def plane_axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(up, side)`` in the plane: up as near the base's z as the plane allows."""
    up = np.array([0.0, 0.0, 1.0]) - n[2] * n
    up /= np.linalg.norm(up)
    return up, np.cross(up, n)


def _blob(p, dist, sel, c, n, up, side) -> dict:
    """A blob of points proud of the plane: where it is, how big (see ``KNOB_GATE``)."""
    kp, kd = p[sel].astype(float), dist[sel].astype(float)
    vv, uu = np.nonzero(sel)
    front = kp[kd >= np.percentile(kd, 70)].mean(0)
    foot = front - ((front - c) @ n) * n
    flat = np.column_stack([(kp - foot) @ side, (kp - foot) @ up])
    _, evec = np.linalg.eigh(np.cov(flat.T))
    long2 = evec[:, 1]
    bar = long2[0] * side + long2[1] * up
    bar = bar if bar @ up >= 0 else -bar
    return {
        "px": int(sel.sum()), "uv": [float(uu.mean()), float(vv.mean())],
        "box": [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())],
        "front": front, "foot": foot, "out": float(np.percentile(kd, 90)),
        "bar": bar, "bar_deg_from_up": float(np.degrees(np.arccos(min(1.0, abs(bar @ up))))),
        "long": float(np.ptp(flat @ long2)), "across": float(np.ptp(flat @ evec[:, 0])),
    }  # fmt: skip


def gate(b: dict) -> list[str]:
    """Why the blob isn't the knob (``KNOB_GATE``); empty: it may be."""
    why = []
    if b["px"] < KNOB_GATE["px"]:
        why.append(f"{b['px']} px < {KNOB_GATE['px']}")
    for key in ("out", "across", "long"):
        lo, hi = KNOB_GATE[key]
        if not lo <= b[key] <= hi:
            why.append(f"{key} {b[key] * 1000:.0f} mm not in {lo * 1000:.0f}-{hi * 1000:.0f}")
    return why


def fit_view(frames: list[dict], marker: dict | None = MARKER, name: str = "",
             prior: dict | None = None) -> dict:  # fmt: skip
    """
    One pose: the plane, the knob on it, the marker (see the module). ``marker`` None: no ArUco
    looked for. ``prior`` (``{"foot", "n", "up"}``, base frame: e.g. ICP's knob): where the face
    and the knob should be; the search is then round it (``ICP_BOX``) unless the marker is seen.
    """
    import cv2

    p, t_bc, k = view_points(frames)
    cam = t_bc[:3, 3]
    nrm = normals(p)
    mk = find_marker(frames[0]["color"], k, marker) if marker else None
    h, w = p.shape[:2]
    cos = np.cos(np.radians(FACE_DEG))
    finite = np.isfinite(p).all(2)
    if prior is not None:  # the face: round the prior's knob, its normal
        n0 = np.asarray(prior["n"], float)
        with np.errstate(invalid="ignore"):
            on = finite & (np.linalg.norm(p - np.asarray(prior["foot"]), axis=2) < PRIOR_FACE_R)
    else:  # the commonest normal round the marker, else round the image's middle
        u0, v0 = mk["px"].mean(0) if mk is not None else (w / 2, h / 2)
        box = nrm[max(0, int(v0) - 200) : int(v0) + 200, max(0, int(u0) - 200) : int(u0) + 200]
        cand = box.reshape(-1, 3)
        cand = cand[np.isfinite(cand).all(1)]
        if len(cand) < 100:
            raise ValueError(f"{name}: too little depth near the image's middle / the marker")
        probe = thin(cand, 400)
        votes = (np.abs(probe @ thin(cand, 4000).T) > cos).sum(1)
        n0 = probe[int(np.argmax(votes))]
        on = finite
    with np.errstate(invalid="ignore"):
        on = on & (np.abs(np.nansum(nrm * n0, 2)) > cos)
    if on.sum() < 500:
        raise ValueError(f"{name}: no face (too few pixels with its normal)")
    n, c, inl, rms = ransac_plane(thin(p[on].astype(float), RANSAC_POINTS))
    if n @ (cam - c) < 0:
        n = -n
    up, side = plane_axes(n)
    with np.errstate(invalid="ignore"):
        dist = (p - c) @ n
    out = {"name": name, "n": n, "c": c, "d": float(n @ c), "rms": rms,
           "inliers": float(inl.mean()), "cam": cam, "t_bc": t_bc,
           "cam_dist": float(abs((cam - c) @ n)), "marker": None, "knob": None}  # fmt: skip
    # the marker: its centre on the plane (depth), its normal and side (colour)
    if mk is not None:
        on_plane = np.array([_ray_on_plane(q, k, t_bc, n, c) for q in mk["px"]])
        centre = on_plane.mean(0)
        n_mk = t_bc[:3, :3] @ mk["r_cm"][:, 2]
        n_mk = n_mk if n_mk @ n > 0 else -n_mk
        cam_c = np.linalg.inv(t_bc) @ np.r_[centre, 1.0]
        out["marker"] = {
            "px": mk["px"], "centre": centre, "corners": on_plane,
            "side_depth": float(np.mean([np.linalg.norm(on_plane[i] - on_plane[(i + 1) % 4])
                                         for i in range(4)])),
            "side_implied": float(cam_c[2] / mk["t_unit"][2]),
            "normal_colour": n_mk,
            "normal_deg": float(np.degrees(np.arccos(np.clip(n_mk @ n, -1, 1)))),
            "t_unit": mk["t_unit"], "reproj_px": mk["reproj_px"],
        }  # fmt: skip
    # where to look: round the marker, else in the box round the prior's knob, else the face
    with np.errstate(invalid="ignore"):
        proud = finite & (dist > PROUD[0]) & (dist < PROUD[1])
        if out["marker"] is not None:
            centre = out["marker"]["centre"]
            proud &= np.linalg.norm(p - centre, axis=2) < SEARCH_R
            out["search"] = {"by": "aruco", "centre": centre, "radius": SEARCH_R}
        elif prior is not None:
            centre = np.asarray(prior["foot"], float)
            centre = centre - ((centre - c) @ n) * n
            rel = p - centre
            proud &= (np.abs(rel @ side) < ICP_BOX[0]) & (np.abs(rel @ up) < ICP_BOX[1])
            out["search"] = {"by": "icp", "centre": centre, "box": list(ICP_BOX),
                             "up": up, "side": side}  # fmt: skip
        else:
            centre = None
            out["search"] = {"by": "face"}
    # every blob proud of the face there; the knob: one that passes the gate, nearest the centre
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(proud.astype(np.uint8))
    blobs = []
    for i in range(1, n_lab):
        if stats[i, cv2.CC_STAT_AREA] < BLOB_MIN_PX:
            continue
        b = _blob(p, dist, lab == i, c, n, up, side)
        b["label"], b["why"] = i, gate(b)
        b["ok"] = not b["why"]
        blobs.append(b)
    good = [b for b in blobs if b["ok"]]
    if good:
        if centre is not None:
            best = min(good, key=lambda b: float(np.linalg.norm(b["foot"] - centre)))
        else:
            best = max(good, key=lambda b: b["px"])
        out["knob"] = {key: v for key, v in best.items() if key not in ("label", "why", "ok")}
        if centre is not None:
            off = best["foot"] - centre
            out["knob"]["from_search_centre"] = [float(off @ side), float(off @ up)]
    out["candidates"] = [{key: b[key] for key in ("foot", "out", "long", "across", "px", "ok",
                                                  "why", "uv")} for b in blobs]  # fmt: skip
    chosen = best["label"] if good else None
    out["_mask"] = {"plane": np.abs(dist) < PLANE_TOL,
                    "knob": lab == chosen if chosen is not None else None}  # fmt: skip
    out["_cloud"] = thin(p[finite].astype(float), CLOUD_POINTS)
    return out


def icp_prior(frames_by_view: dict, wide: bool = True, guess=None) -> dict:
    """ICP of the cabinet's CAD (``cabinet.fit_cabinet``) on all the poses' depth: where it puts
    the knob's foot (its axis on the edge), the edge's normal and up; ``cad``: its points, thin.
    On a flat face ICP slides: its knob is good to ~2 mm out of the face, a few cm across and
    up (14.12.: 3-9 cm up), so it only says where to look (``ICP_BOX``)."""
    from team_solution import knob
    from team_solution.door import CELL_FILE, DoorCell

    cell, cad = DoorCell.load(), cabinet.CabinetCad.load(CELL_FILE)
    cloud = cabinet.voxel_down(
        np.vstack([cabinet.depth_cloud(f) for fs in frames_by_view.values() for f in fs])
    )
    t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell, guess=guess, wide=wide)
    moved = cell.moved(t)
    n, _, up = knob.door_plane(moved)
    disc = knob.nominal_disc(moved)
    door, _ = cad.door_in_base(cell)
    pts = np.vstack([cad.body, door]) @ t[:3, :3].T + t[:3, 3]
    log.info("ICP: rms %.1f mm, %.0f %% inliers; the CAD's knob at %s mm", rms * 1000, frac * 100,
             np.round(disc * 1000, 1).tolist())  # fmt: skip
    return {"t": t, "rms": rms, "inliers": frac, "disc": disc, "foot": disc - knob.H_FACE * n,
            "n": n, "up": up, "cad": cabinet.voxel_down(pts, CAD_VOXEL)}  # fmt: skip


def combine(views: list[dict]) -> dict:
    """The poses together: the mean plane, the knob's foot on it, the spreads."""
    ns = np.array([v["n"] for v in views])
    n = ns.mean(0)
    n /= np.linalg.norm(n)
    d = float(np.mean([v["d"] for v in views]))
    up, side = plane_axes(n)
    res = {
        "normal": n, "d": d, "rms": float(np.mean([v["rms"] for v in views])),
        "normal_spread_deg": float(max(np.degrees(np.arccos(np.clip(ns @ n, -1, 1))))),
        "d_spread": float(np.ptp([v["d"] for v in views])),
        "yaw_deg": float(np.degrees(np.arctan2(-n[1], -n[0]))),
        "tilt_deg": float(np.degrees(np.arcsin(abs(n[2])))), "up": up, "side": side,
    }  # fmt: skip
    knobs = [v["knob"] for v in views if v["knob"]]
    if knobs:
        feet = np.array([kb["foot"] for kb in knobs])
        f = feet.mean(0)
        f -= (f @ n - d) * n
        bar = np.mean([kb["bar"] for kb in knobs], 0)
        bar -= (bar @ n) * n
        bar /= np.linalg.norm(bar)
        res["knob"] = {
            "foot": f, "axis": n, "front": f + n * float(np.mean([kb["out"] for kb in knobs])),
            "out": float(np.mean([kb["out"] for kb in knobs])), "bar": bar,
            "long": float(np.median([kb["long"] for kb in knobs])),
            "across": float(np.median([kb["across"] for kb in knobs])),
            "spread_side": float(np.ptp(feet @ side)), "spread_up": float(np.ptp(feet @ up)),
            "views": len(knobs),
        }  # fmt: skip
        rel = [(kb["foot"] - v["marker"]["centre"]) for v, kb in zip(views, [v["knob"] for v in
               views], strict=True) if kb and v["marker"]]  # fmt: skip
        if rel:
            rel = np.array(rel)
            res["knob"]["from_marker_side_up"] = [float(np.mean(rel @ side)),
                                                  float(np.mean(rel @ up))]  # fmt: skip
            res["knob"]["from_marker_spread"] = [float(np.ptp(rel @ side)), float(np.ptp(rel @ up))]
    mks = [v["marker"] for v in views if v["marker"]]
    if mks:
        res["marker"] = {
            "centre": np.mean([m["centre"] for m in mks], 0),
            "centre_spread": np.ptp([m["centre"] for m in mks], 0),
            "side_depth": float(np.mean([m["side_depth"] for m in mks])),
            "side_implied": float(np.mean([m["side_implied"] for m in mks])),
            "normal_deg": float(np.mean([m["normal_deg"] for m in mks])),
        }  # fmt: skip
    return res


# ---------------------------------------------------------------- output


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items() if not k.startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return np.round(v.astype(float), 6).tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _project(pt, t_bc, k) -> tuple[int, int]:
    q = np.linalg.inv(t_bc) @ np.r_[pt, 1.0]
    return int(k["fx"] * q[0] / q[2] + k["cx"]), int(k["fy"] * q[1] / q[2] + k["cy"])


def overlay(frames_by_view: dict, views: list[dict], path: Path) -> None:
    """Each pose's colour image: the plane's points green, the knob's yellow, the marker
    magenta, the knob's foot red, its front blue; the ICP search box cyan, ICP's knob a magenta
    cross; each candidate blob: a green ring if it passed the gate, a red x if not (one row a
    pose, half size)."""
    import cv2
    from PIL import Image

    rows = []
    for v in views:
        img = np.asarray(frames_by_view[v["name"]][0]["color"])[..., :3].copy()
        m = v["_mask"]["plane"]
        img[m] = (0.55 * img[m] + 0.45 * np.array([40, 230, 60])).astype(np.uint8)
        if v["_mask"]["knob"] is not None:
            m = v["_mask"]["knob"]
            img[m] = (0.3 * img[m] + 0.7 * np.array([255, 220, 0])).astype(np.uint8)
        if v["marker"]:
            cv2.polylines(img, [np.int32(v["marker"]["px"])], True, (255, 0, 255), 2)
        k = frames_by_view[v["name"]][0]["intrinsics"]
        t_bc = v["t_bc"]
        s = v.get("search", {})
        if s.get("by") == "icp":
            c, a, b = s["centre"], s["side"] * s["box"][0], s["up"] * s["box"][1]
            corners = [c - a - b, c + a - b, c + a + b, c - a + b]
            pts = np.int32([_project(q, t_bc, k) for q in corners])
            cv2.polylines(img, [pts], True, (0, 230, 255), 2)
            u, vv = _project(c, t_bc, k)
            cv2.drawMarker(img, (u, vv), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
        for cand in v.get("candidates", []):
            u, vv = (int(x) for x in cand["uv"])
            if cand["ok"]:
                cv2.circle(img, (u, vv), 22, (40, 255, 40), 3)
            else:
                cv2.drawMarker(img, (u, vv), (255, 40, 40), cv2.MARKER_TILTED_CROSS, 26, 3)
        if v["knob"]:
            red, blue = (255, 40, 40), (0, 160, 255)
            for pt, col in ((v["knob"]["foot"], red), (v["knob"]["front"], blue)):
                cv2.circle(img, _project(pt, t_bc, k), 7, col, -1)
        label = f"{v['name']}: search by {s.get('by', '?')}"
        cv2.putText(img, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        rows.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    Image.fromarray(np.vstack(rows)).save(path)


def report(views: list[dict], res: dict) -> None:
    mm = 1000
    for v in views:
        kb, mk = v["knob"], v["marker"]
        cands = v.get("candidates", [])
        log.info("%s: plane rms %.1f mm, %.0f %% inliers, camera %.2f m off; marker %s; search by "
                 "%s: %d candidate blobs, %d pass the gate; knob %s",
                 v["name"], v["rms"] * mm, v["inliers"] * 100, v["cam_dist"],
                 "seen" if mk else "NOT seen", v.get("search", {}).get("by"), len(cands),
                 sum(c["ok"] for c in cands),
                 f"{kb['px']} px, {kb['out'] * mm:.0f} mm out, {kb['across'] * mm:.0f} x "
                 f"{kb['long'] * mm:.0f} mm" if kb else "NOT found")  # fmt: skip
        for c in cands:
            if not c["ok"]:
                log.info("    rejected a blob at %s mm: %s", np.round(c["foot"] * mm).tolist(),
                         "; ".join(c["why"]))  # fmt: skip
    log.info("PLANE  normal (out) %s, normal . p = %.4f m | rms %.1f mm, poses agree to "
             "%.2f deg / %.1f mm | turned %.1f deg about z, %.2f deg off vertical",
             np.round(res["normal"], 4).tolist(), res["d"], res["rms"] * mm,
             res["normal_spread_deg"], res["d_spread"] * mm, res["yaw_deg"],
             res["tilt_deg"])  # fmt: skip
    kb = res.get("knob")
    if kb:
        log.info("KNOB (rough)  foot on the plane %s mm, axis = the plane's normal, front %.0f mm "
                 "out; bar %s, ~%.0f x %.0f mm in the depth | %d poses agree to %.0f mm sideways, "
                 "%.0f mm up",
                 np.round(kb["foot"] * mm, 1).tolist(), kb["out"] * mm,
                 np.round(kb["bar"], 3).tolist(), kb["long"] * mm, kb["across"] * mm, kb["views"],
                 kb["spread_side"] * mm, kb["spread_up"] * mm)  # fmt: skip
        if "from_marker_side_up" in kb:
            log.info("KNOB from the marker's centre: %.0f mm sideways, %.0f mm up (poses agree to "
                     "%.0f / %.0f mm)", *(np.array(kb["from_marker_side_up"]) * mm),
                     *(np.array(kb["from_marker_spread"]) * mm))  # fmt: skip
    else:
        log.warning("KNOB not found in any pose")
    icp = res.get("icp")
    if icp:
        msg = (
            f"ICP: rms {icp['rms'] * mm:.1f} mm, {icp['inliers'] * 100:.0f} % inliers; its knob "
            f"{np.round(icp['foot'] * mm, 1).tolist()} mm"
        )
        if "knob_minus_icp" in icp:
            e = icp["knob_minus_icp"]
            msg += (
                f"; the detected knob is {e['out'] * mm:+.0f} mm out, {e['across'] * mm:+.0f} "
                f"across, {e['up'] * mm:+.0f} up from it (ICP slides on the flat face)"
            )
        log.info(msg)
    mk = res.get("marker")
    if mk:
        log.info("ARUCO check: its normal (colour) %.1f deg off the plane's; side %.1f mm on the "
                 "plane, %.1f mm makes colour agree with depth (= the printed side if the depth's "
                 "scale is right); centre spread between poses %s mm", mk["normal_deg"],
                 mk["side_depth"] * mm, mk["side_implied"] * mm,
                 np.round(mk["centre_spread"] * mm, 1).tolist())  # fmt: skip


def fit_folder(folder: Path, names: list[str], marker: dict | None = MARKER,
               out: Path | None = None, icp: str = "auto", wide: bool = True,
               guess=None):  # fmt: skip
    """
    Fit the poses ``names`` recorded under ``folder/<name>/``; write the results to ``out``.
    ``marker`` None: no ArUco. ``icp``: ``"auto"`` (ICP where a pose doesn't see the marker),
    ``"always"`` (ICP too; the search is round the marker where seen), ``"never"``. ``wide``,
    ``guess``: ``cabinet.fit_cabinet``'s.
    """
    out = Path(out or folder)
    out.mkdir(parents=True, exist_ok=True)
    frames_by_view = {name: load_frames(Path(folder) / name) for name in names}
    seen = {
        name: marker is not None
        and find_marker(fs[0]["color"], fs[0]["intrinsics"], marker) is not None
        for name, fs in frames_by_view.items()
    }
    prior = None
    if icp == "always" or (icp == "auto" and not all(seen.values())):
        log.info("ICP of the cabinet's CAD (%s): the marker isn't seen from %s",
                 "wide" if wide else "narrow",
                 [n for n, s in seen.items() if not s] or "-, --icp")  # fmt: skip
        prior = icp_prior(frames_by_view, wide=wide, guess=guess)
    views = [fit_view(frames_by_view[n], marker, n, prior) for n in names]
    res = combine(views)
    if prior is not None:
        res["icp"] = {key: prior[key] for key in ("t", "rms", "inliers", "disc", "foot", "n", "up")}
        if res.get("knob"):
            e = res["knob"]["foot"] - prior["foot"]
            res["icp"]["knob_minus_icp"] = {"out": float(e @ res["normal"]),
                                            "across": float(e @ res["side"]),
                                            "up": float(e @ res["up"])}  # fmt: skip
    report(views, res)
    data = {"frame": "the robot's base (the controller's Base), m", "folder": str(folder),
            "marker": marker, "result": _plain(res), "views": _plain(views)}  # fmt: skip
    (out / "side_plane.json").write_text(json.dumps(data, indent=1))
    extra = {
        "clouds": {v["name"]: np.round(v["_cloud"], 4).tolist() for v in views},
        "joints": {v["name"]: frames_by_view[v["name"]][0]["joints"] for v in views},
    }
    if prior is not None:
        extra["cad"] = np.round(prior["cad"], 4).tolist()
    (out / "side_plane_clouds.json").write_text(json.dumps(extra))
    overlay(frames_by_view, views, out / "side_plane.png")
    log.info("wrote %s, side_plane.png, side_plane_clouds.json", out / "side_plane.json")
    return res, views


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--url", default="http://localhost:8080", help="the hardware server")
    ap.add_argument("--replay", type=Path, help="fit a folder of earlier captures (no robot)")
    ap.add_argument("--order", nargs="+", default=ORDER, metavar="POSE", help="the poses")
    ap.add_argument("--frames", type=int, default=3, help="frames per pose")
    ap.add_argument("--scale", type=float, default=0.1, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--out", type=Path, help="where to write (default data/captures/<time>-plane)")
    ap.add_argument("--marker-dict", default=MARKER["dict"], help="the ArUco check's dictionary")
    ap.add_argument("--marker-id", type=int, default=MARKER["id"])
    ap.add_argument(
        "--no-aruco",
        action="store_true",
        help="ignore any marker: the knob searched round ICP's (the CAD fitted)",
    )
    ap.add_argument("--icp", action="store_true", help="run ICP even when the marker is seen")
    ap.add_argument(
        "--narrow",
        action="store_true",
        help="ICP from fewer starts (faster; fine within ~10 cm / 8 deg of the CAD)",
    )
    ap.add_argument(
        "--cabinet",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "YAW"),
        help="ICP's start: door.cabinet_offset's (m, m, deg); default the CAD's",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 < args.scale <= 1 or args.frames < 1:
        ap.error("--scale in (0, 1], --frames >= 1")
    marker = None if args.no_aruco else {"dict": args.marker_dict, "id": args.marker_id}
    icp = "always" if (args.icp or args.no_aruco) else "auto"
    try:
        guess = None
        if args.cabinet:
            from team_solution.door import DoorCell, cabinet_offset

            guess = cabinet_offset(DoorCell.load(), *args.cabinet)
        fit = {"icp": icp, "wide": not args.narrow, "guess": guess}
        if args.replay:
            names = [n for n in args.order if (args.replay / n).is_dir()]
            if not names:
                raise ValueError(f"none of {args.order} under {args.replay}")
            fit_folder(args.replay, names, marker, args.out or args.replay, **fit)
            return 0
        unknown = [n for n in args.order if n not in POSES]
        if unknown:
            raise ValueError(f"no pose {unknown}; known: {sorted(POSES)}")
        out = args.out or OUT / (time.strftime("%Y%m%d-%H%M%S") + "-plane")
        capture_run(HardwareClient(args.url), POSES, args.order, args.frames,
                    SPEED * args.scale, out)  # fmt: skip
        fit_folder(out, args.order, marker, out, **fit)
    except (DoorError, HardwareError, ValueError, urllib.error.URLError) as err:
        log.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
