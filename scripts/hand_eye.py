"""
Wrist hand-eye calibration from saved frames of a ChArUco board (fallback if the GUI can't).

In the slot: tape the board flat to the table, take 20-25 frames (GUI -> Save frame) with the
arm still, varying height (40-80 cm) and tilting the wrist 20-30 degrees about different axes.
Then, on any PC:

    .venv/bin/python scripts/hand_eye.py data/recordings/ -o data/hand_eye_new.json

Every frame needs ``*_color.png`` and ``*_meta.json`` (intrinsics, flange_posture). The board
defaults are the one used on 8 Dec (7x5, 24 mm squares, DICT_6X6_250). Accept the result only
if the spread is about 5 mm or less: the spread is the most that the board, carried into the base
frame through one view, lands from the mean of all views (it is fixed, so it should not move).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from team_solution.geometry import posture_to_matrix  # noqa: E402

METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
BOARD = {"cols": 7, "rows": 5, "square": 0.024, "marker": 0.01728, "dictionary": "DICT_6X6_250"}


def board_pose(color: np.ndarray, intr: dict, board: dict) -> tuple[np.ndarray, float] | None:
    """4x4 camera <- board and the RMS reprojection error (px), or None if not seen well."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board["dictionary"]))
    cb = cv2.aruco.CharucoBoard(
        (board["cols"], board["rows"]), board["square"], board["marker"], dictionary
    )
    corners, ids, _, _ = cv2.aruco.CharucoDetector(cb).detectBoard(
        cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    )
    if ids is None or len(ids) < 6:
        return None
    obj, img = cb.matchImagePoints(corners, ids)
    k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    # shortcut: RealSense colour distortion is tiny, so its coefficients are used as plain
    # Brown-Conrady; switch to undistorting with the exact model if the spread stays high
    dist = np.asarray(intr.get("distortion") or np.zeros(5), dtype=float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
    # reshape: OpenCV 5 returns the image points as (N, 2), OpenCV 4 as (N, 1, 2)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=-1))))
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(rvec)[0]
    t[:3, 3] = tvec.ravel()
    return t, err


def spread(flange: list[np.ndarray], cam_board: list[np.ndarray], x: np.ndarray):
    """Per view: mm and degrees by which the board in the base frame misses the mean."""
    boards = [f @ x @ c for f, c in zip(flange, cam_board, strict=True)]
    p = np.array([b[:3, 3] for b in boards])
    mm = np.linalg.norm(p - p.mean(axis=0), axis=1) * 1000
    u, _, vt = np.linalg.svd(sum(b[:3, :3] for b in boards))
    r_mean = u @ vt
    deg = np.array(
        [np.degrees(np.linalg.norm(cv2.Rodrigues(r_mean.T @ b[:3, :3])[0])) for b in boards]
    )
    return mm, deg


def solve(flange: list[np.ndarray], cam_board: list[np.ndarray]) -> dict:
    """flange: base <- flange, cam_board: camera <- board, per view. Returns every method."""
    out = {}
    for name, method in METHODS.items():
        try:
            r, t = cv2.calibrateHandEye(
                [f[:3, :3] for f in flange],
                [f[:3, 3] for f in flange],
                [c[:3, :3] for c in cam_board],
                [c[:3, 3] for c in cam_board],
                method=method,
            )
        except cv2.error as e:  # one method failing must not lose the others
            print(f"{name}: failed ({str(e).strip().splitlines()[-1][:60]})")
            continue
        x = np.eye(4)
        x[:3, :3], x[:3, 3] = r, t.ravel()
        mm, deg = spread(flange, cam_board, x)
        out[name] = {
            "x": x,
            "spread_mm": float(mm.max()),
            "spread_deg": float(deg.max()),
            "per_view_mm": mm,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", type=Path, help="folders of *_color.png/*_meta.json")
    ap.add_argument("-o", "--out", type=Path, required=True, help="result JSON (not overwritten)")
    ap.add_argument("--max-px", type=float, default=1.0, help="drop views with worse PnP error")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: pick a new name")

    names, flange, cam_board = [], [], []
    for meta_file in sorted(m for d in a.folders for m in d.glob("*_meta.json")):
        meta = json.loads(meta_file.read_text())
        color = cv2.imread(str(meta_file).replace("_meta.json", "_color.png"))
        if color is None or meta.get("camera_mount", "wrist") != "wrist":
            continue
        # frames are RGB-ordered in memory but saved PNGs load as BGR: either works for gray
        found = board_pose(color, meta["intrinsics"], BOARD)
        if found is None or found[1] > a.max_px:
            print(
                f"skip {meta_file.name}: "
                + ("board not found" if found is None else f"PnP error {found[1]:.2f} px")
            )
            continue
        names.append(f"{meta_file.parent.name}/{meta_file.name}")
        flange.append(posture_to_matrix(meta["flange_posture"]))
        cam_board.append(found[0])
    if len(names) < 8:
        sys.exit(f"only {len(names)} usable views: take at least 15 with more wrist tilt")

    res = solve(flange, cam_board)
    if not res:
        sys.exit("every method failed: take views with more wrist tilt")
    # a view far off the rest is a bad pose stamp or a blurred board: drop it once and re-solve
    mm = min(res.values(), key=lambda r: r["spread_mm"])["per_view_mm"]
    bad = [i for i in range(len(names)) if mm[i] > max(3 * np.median(mm), 10)]
    if bad and len(names) - len(bad) >= 8:
        for i in bad:
            print(f"drop {names[i]}: {mm[i]:.1f} mm off the rest")
        keep = [i for i in range(len(names)) if i not in bad]
        names = [names[i] for i in keep]
        flange = [flange[i] for i in keep]
        cam_board = [cam_board[i] for i in keep]
        res = solve(flange, cam_board)
    for name, r in res.items():
        print(f"{name:11s} spread {r['spread_mm']:5.1f} mm {r['spread_deg']:4.2f} deg")
    best = min(res, key=lambda n: res[n]["spread_mm"])
    print(f"best: {best}; worst views:")
    for i in np.argsort(-res[best]["per_view_mm"])[:3]:
        print(f"  {names[i]}  {res[best]['per_view_mm'][i]:.1f} mm")

    a.out.write_text(
        json.dumps(
            {
                "extrinsics": res[best]["x"].tolist(),
                "mount": "wrist",
                "method": best,
                "views": len(names),
                "spread_mm": res[best]["spread_mm"],
                "spread_deg": res[best]["spread_deg"],
                "methods": {
                    n: {"spread_mm": r["spread_mm"], "spread_deg": r["spread_deg"]}
                    for n, r in res.items()
                },
                "board": BOARD,
                "frames": names,
            },
            indent=2,
        )
    )
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
