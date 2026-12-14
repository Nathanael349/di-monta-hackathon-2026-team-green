"""
How good is ICP? Fit the cabinet to recorded depth captures (``capture_poses``' folders: pose2,
pose3, ...), each pose alone and all merged, as the task would (``cabinet.fit_cabinet`` from the
CAD), and compare with where the cabinet really is (``--actual``: e.g. the pose the knob was
gripped at). Prints the knob's error per fit along the knob's own axes; writes a file for RViz
(``ros2 run team_green_ros fit_view FILE``, ``make icp-view``): the depth cloud, the cabinet's
CAD where each fit puts it and where it is, the knobs, the cameras.

    python -m team_solution.icp_check data/captures/20261211-124123 --poses pose2 pose3 \\
        --actual 0.0571 0.0336 -1.594 0.0051 --out data/icp_check.json

``--actual DX DY YAW [UP]``: ``door.cabinet_offset``'s parameters (m, m, deg) and a height (m).
11.12.: the cabinet the knob was gripped at was 0.0571 0.0336 -1.594, up 0.0051 (open3's
"placed"). Without it, only the fits.

The knob's error is split along its axes (``knob.door_plane``): ``depth`` along the knob's axis
(out of the door's edge: the touch finds it), ``across`` the bar (horizontal: the looks and the
grip's search find it), ``up``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from team_solution import cabinet, knob
from team_solution.door import CELL_FILE, DoorCell, cabinet_offset, cabinet_shift

log = logging.getLogger(__name__)

SHOW_VOXEL = 0.012  # m: the points sent to RViz, thinned to one per this
# the knob's side face: the door's lock-side edge round the knob, seen in the depth. Within
# FACE (across the bar, up) of the knob's axis; on the face: within FACE_DEPTH of the edge's
# plane; the knob: sticking out of it by KNOB_OUT (its disc 24-30 mm out, the plate 3 mm)
FACE = (0.10, 0.10)  # m
FACE_DEPTH = 0.012  # m
KNOB_OUT = (0.010, 0.045)  # m
KNOB_MIN = 15  # points: fewer, the knob isn't seen


def load_frames(folder: Path) -> list[dict]:
    """A pose's frames as ``hw.rgbd()`` gives them: ``<pose>_<i>_meta.json`` + ``_depth.png``."""
    import cv2

    frames = []
    for meta in sorted(folder.glob("*_meta.json")):
        depth = cv2.imread(str(meta).replace("_meta.json", "_depth.png"), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        frames.append(dict(json.loads(meta.read_text()), depth=depth))
    if not frames:
        raise FileNotFoundError(f"no *_meta.json + _depth.png in {folder}")
    return frames


def cad_points(cad: cabinet.CabinetCad, cell: DoorCell, t) -> np.ndarray:
    """The cabinet's CAD points (body and door) moved by ``t`` (real = ``t`` @ the CAD's)."""
    door, _ = cad.door_in_base(cell)
    pts = np.vstack([cad.body, door])
    return pts @ t[:3, :3].T + t[:3, 3]


def axes(cell: DoorCell) -> np.ndarray:
    """3x3, rows: the knob's axis (depth), across the bar (horizontal), up."""
    n, _, up = knob.door_plane(cell)
    return np.array([n, np.cross(up, n), up])


def side_face(points, cell: DoorCell) -> dict:
    """What of the knob's side face (``FACE``) the points (base frame) show, ``cell`` placed
    where the cabinet is thought to be: ``face_points`` on the edge's plane, ``knob_points``
    sticking out of it, and if enough (``KNOB_MIN``), ``knob`` (their centre, base frame) and
    ``knob_off_mm``: how far that is from the knob's axis there (``across``, ``up``) and how far
    out of the edge (``out``, the disc's face: ``knob.H_FACE``). The knob seen where the
    cabinet's pose puts it: the camera and the pose agree."""
    ax = axes(cell)
    disc = knob.nominal_disc(cell)
    edge = disc - knob.H_FACE * ax[0]
    rel = (np.asarray(points, float) - edge) @ ax.T  # out of the edge, across, up
    inside = (np.abs(rel[:, 1]) < FACE[0]) & (np.abs(rel[:, 2]) < FACE[1])
    face = inside & (np.abs(rel[:, 0]) < FACE_DEPTH)
    out_ = inside & (rel[:, 0] > KNOB_OUT[0]) & (rel[:, 0] < KNOB_OUT[1])
    got = {"face_points": int(face.sum()), "knob_points": int(out_.sum())}
    if out_.sum() >= KNOB_MIN:
        r = np.median(rel[out_], axis=0)
        got["knob"] = (edge + r @ ax).tolist()
        got["knob_off_mm"] = {"out": 1000 * float(np.max(rel[out_, 0])),
                              "across": 1000 * float(r[1]), "up": 1000 * float(r[2])}  # fmt: skip
    return got


def check(capture: Path, poses, actual=None) -> dict:
    """Fits per pose and merged, the errors, and what RViz shows (see the module)."""
    cell, cad = DoorCell.load(), cabinet.CabinetCad.load(CELL_FILE)
    frames = {p: load_frames(capture / p) for p in poses}
    t_real = None
    if actual is not None:
        t_real = cabinet_offset(cell, *actual[:3])
        if len(actual) > 3:
            t_real[2, 3] += actual[3]
    real = None if t_real is None else knob.nominal_disc(cell.moved(t_real))
    ax = axes(cell.moved(t_real) if t_real is not None else cell)
    runs = {p: [p] for p in poses}
    if len(poses) > 1:
        runs["+".join(poses)] = list(poses)
    fits = []
    for name, use in runs.items():
        cloud = cabinet.voxel_down(
            np.vstack([cabinet.depth_cloud(f) for p in use for f in frames[p]])
        )
        t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell)
        disc = knob.nominal_disc(cell.moved(t))
        f = {"name": name, "t": t.tolist(), "rms_mm": 1000 * rms, "inliers": frac,
             "shift": cabinet_shift(cell, t), "knob": disc.tolist()}  # fmt: skip
        if real is not None:
            e = ax @ (disc - real) * 1000
            f["error_mm"] = {"depth": e[0], "across": e[1], "up": e[2],
                             "total": float(np.linalg.norm(e))}  # fmt: skip
        fits.append(f)
        msg = f"{name:12s} rms {1000 * rms:4.1f} mm, inliers {frac:.2f}"
        if "error_mm" in f:
            e = f["error_mm"]
            msg += (f"; the knob {e['total']:5.1f} mm off: depth {e['depth']:+6.1f}, across "
                    f"{e['across']:+6.1f}, up {e['up']:+6.1f}")  # fmt: skip
        log.info(msg)
    for p in poses:
        pts = np.vstack([cabinet.depth_cloud(f) for f in frames[p]])
        for label, t in (("the fit", np.asarray(fits[-1]["t"])), ("the actual", t_real)):
            if t is None:
                continue
            got = side_face(pts, cell.moved(t))
            off = got.get("knob_off_mm")
            log.info("%s: the knob's side face, %s cabinet: %d points on it, %d sticking out%s",
                     p, label, got["face_points"], got["knob_points"],
                     "" if off is None else f": the knob {off['across']:+.0f} mm across, "
                     f"{off['up']:+.0f} up from where it puts it")  # fmt: skip
    show = {
        "clouds": {
            p: cabinet.voxel_down(
                np.vstack([cabinet.depth_cloud(f) for f in frames[p]]), SHOW_VOXEL
            ).tolist()
            for p in poses
        },  # fmt: skip
        "cameras": {p: _camera(frames[p][0]) for p in poses},
        "fits": [
            dict(f, points=_thin(cad_points(cad, cell, np.asarray(f["t"])))) for f in fits
        ],  # fmt: skip
    }
    if t_real is not None:
        show["actual"] = {"t": t_real.tolist(), "knob": real.tolist(),
                          "points": cabinet.voxel_down(cad_points(cad, cell, t_real),
                                                       SHOW_VOXEL).tolist()}  # fmt: skip
    show["axes"] = ax.tolist()
    return show


def _thin(pts) -> list:
    return cabinet.voxel_down(pts, SHOW_VOXEL).tolist()


def _camera(frame: dict) -> dict:
    t = cabinet.frame_flange(frame) @ cabinet.flange_cam(frame)
    return {"pos": t[:3, 3].tolist(), "z": t[:3, 2].tolist()}


def _rounded(v):
    """Lists of floats to 0.1 mm (the file is mostly points)."""
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    return round(v, 4) if isinstance(v, float) else v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.icp_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("capture", type=Path, help="a capture_poses folder (pose1/, pose2/, ...)")
    ap.add_argument("--poses", nargs="+", default=["pose2", "pose3"])
    ap.add_argument("--actual", nargs="+", type=float, metavar="DX DY YAW [UP]",
                    help="where the cabinet really is")  # fmt: skip
    ap.add_argument("--out", type=Path, default=Path("data/icp_check.json"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    show = check(args.capture, args.poses, args.actual)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_rounded(show)))
    log.info("for RViz: %s (make icp-view ICP_VIEW=%s)", args.out, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
