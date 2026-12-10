"""Labels from the robot's own pose: no clicking, no depth.

Every wrist frame knows where the camera was (flange posture x hand-eye result). So:

project      one touch of the part gives its 3D point; draw it into every frame of that session
             -> label lines for center_annotations.jsonl, plus a contact sheet to check by eye
triangulate  the part's pixel in 2+ frames from different poses -> its 3D point, colour only

    python project_labels.py project --target handle_center --touch TOUCH_meta.json --tip 0.20 \\
        --session robot_20261210 FRAMES_DIR [...] -o projected.jsonl
    python project_labels.py project --target nut_center --point 0.41 -0.93 1.12 FRAMES_DIR ...
    python project_labels.py triangulate --labels center_annotations.jsonl --target handle_center \\
        --session robot_20261210

Read before trusting a label:
- the machine must not have moved between the touch and the frames (same session);
- the frames' hand-eye result must be valid for that session (the camera came off on 9 Dec: use
  --extrinsics NEW_hand_eye.json to override what the frames carry);
- --tip is the distance flange -> touching point along the tool's z axis, in metres. The cell's
  frames have tcp_posture == flange_posture (no tool tip set on the controller), so a touch
  records the FLANGE unless --tip is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from team_solution.geometry import posture_to_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def camera_pose(meta: dict, extrinsics=None) -> np.ndarray:
    """4x4 base <- camera for a wrist frame."""
    x = np.asarray(extrinsics if extrinsics is not None else meta["extrinsics"], float)
    if meta.get("camera_mount", "wrist") != "wrist":
        return x
    return posture_to_matrix(meta["flange_posture"]) @ x


def camera_matrix(intr: dict) -> tuple[np.ndarray, np.ndarray]:
    k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    # shortcut: the colour stream's (inverse) Brown-Conrady coefficients are tiny and used as
    # plain OpenCV ones; below 1 px here, switch to the exact model if labels look shifted
    return k, np.asarray(intr.get("distortion") or np.zeros(5), float)


def project(point_base, meta: dict, extrinsics=None) -> tuple[float, float] | None:
    """Pixel of a base-frame point in this frame, or None if behind the camera or outside."""
    t = np.linalg.inv(camera_pose(meta, extrinsics))
    p = t[:3, :3] @ np.asarray(point_base, float) + t[:3, 3]
    if p[2] <= 0.05:
        return None
    k, dist = camera_matrix(meta["intrinsics"])
    uv = cv2.projectPoints(p[None], np.zeros(3), np.zeros(3), k, dist)[0][0, 0]
    w, h = meta["intrinsics"]["width"], meta["intrinsics"]["height"]
    return (float(uv[0]), float(uv[1])) if 0 <= uv[0] < w and 0 <= uv[1] < h else None


def triangulate(observations) -> tuple[np.ndarray, list[float]]:
    """observations: [(meta, (u, v), extrinsics or None)], 2+ views. Least-squares ray crossing.

    Returns the base-frame point and each view's reprojection error in px."""
    a, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for meta, uv, ext in observations:
        k, dist = camera_matrix(meta["intrinsics"])
        n = cv2.undistortPoints(np.array([[uv]], float), k, dist)[0, 0]
        pose = camera_pose(meta, ext)
        d = pose[:3, :3] @ np.array([n[0], n[1], 1.0])
        d /= np.linalg.norm(d)
        o = pose[:3, 3]
        m = np.eye(3) - np.outer(d, d)  # distance to the ray, squared, is |m (p - o)|^2
        a += m
        b += m @ o
        rays.append(d)
    if len(rays) < 2 or np.linalg.cond(a) > 1e8:
        raise ValueError("need 2+ views from different directions")
    p = np.linalg.solve(a, b)
    err = []
    for meta, uv, ext in observations:
        q = project(p, meta, ext)
        err.append(float(np.hypot(q[0] - uv[0], q[1] - uv[1])) if q else float("inf"))
    return p, err


def frames_in(folders):
    for d in folders:
        yield from sorted(Path(d).glob("*_meta.json"))


def cmd_project(a):
    if a.point:
        point = np.array(a.point)
    else:
        touch = json.loads(Path(a.touch).read_text())
        point = (posture_to_matrix(touch["tcp_posture"]) @ np.array([0, 0, a.tip, 1.0]))[:3]
    ext = json.loads(Path(a.extrinsics).read_text())["extrinsics"] if a.extrinsics else None
    print(f"{a.target} at {np.round(point, 4).tolist()} m (base frame)")
    lines, tiles = [], []
    for mf in frames_in(a.frames):
        meta = json.loads(mf.read_text())
        uv = project(point, meta, ext)
        color = Path(str(mf).replace("_meta.json", "_color.png"))
        if uv is None or not color.exists():
            continue
        rel = (
            color.resolve().relative_to(ROOT.resolve())
            if ROOT.resolve() in color.resolve().parents
            else color
        )
        lines.append(
            {
                "image": str(rel),
                "target": a.target,
                "center": [round(uv[0]), round(uv[1])],
                "capture_session": a.session,
                "use_for_training": True,
                "review_status": "projected_from_touch",
            }
        )
        img = cv2.imread(str(color))
        h = max(img.shape[:2]) // 14
        x, y = map(round, uv)
        img = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT)
        tile = cv2.resize(img[y : y + 2 * h, x : x + 2 * h], (200, 200))
        cv2.drawMarker(tile, (100, 100), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
        cv2.putText(tile, mf.stem[:18], (3, 14), 0, 0.4, (0, 255, 0), 1)
        tiles.append(tile)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in lines))
    print(f"{len(lines)} labels -> {a.out}")
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
        sheet = np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(Path(a.out).with_suffix(".jpg")), sheet)
        print(f"check them: {Path(a.out).with_suffix('.jpg')} (red cross = projected point)")


def cmd_triangulate(a):
    ext = json.loads(Path(a.extrinsics).read_text())["extrinsics"] if a.extrinsics else None
    obs = []
    for line in Path(a.labels).read_text().splitlines():
        r = json.loads(line)
        if r["target"] != a.target or r.get("capture_session") != a.session or "center" not in r:
            continue
        meta_file = ROOT / r["image"].replace("_color.png", "_meta.json")
        if meta_file.exists():
            obs.append((json.loads(meta_file.read_text()), tuple(r["center"]), ext))
    p, err = triangulate(obs)
    print(f"{a.target} from {len(obs)} views: {np.round(p, 4).tolist()} m (base frame)")
    print(f"reprojection error px: median {np.median(err):.1f}, worst {max(err):.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("project")
    p.add_argument("frames", nargs="+")
    p.add_argument("--target", required=True, choices=["handle_center", "nut_center"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--point", type=float, nargs=3, help="x y z in m, robot base frame")
    g.add_argument("--touch", help="meta/posture JSON saved with the tip on the part")
    p.add_argument(
        "--tip", type=float, default=0.0, help="flange -> touching point along tool z, m"
    )
    p.add_argument("--session", required=True, help="capture_session name for the labels")
    p.add_argument("--extrinsics", help="hand-eye JSON to use instead of the frames' own")
    p.add_argument("-o", "--out", required=True)
    t = sub.add_parser("triangulate")
    t.add_argument("--labels", required=True)
    t.add_argument("--target", required=True, choices=["handle_center", "nut_center"])
    t.add_argument("--session", required=True)
    t.add_argument("--extrinsics")
    a = ap.parse_args()
    cmd_project(a) if a.cmd == "project" else cmd_triangulate(a)


if __name__ == "__main__":
    main()
