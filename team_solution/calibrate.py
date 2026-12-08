"""
Hand-eye calibration of the camera: print a board, capture views, solve. See docs/calibration.md.

    python -m team_solution.calibrate board                  # data/calib/board.png to print
    python -m team_solution.calibrate capture --square 0.0351 # slot: robot moves through views
    python -m team_solution.calibrate capture --manual       # slot: you move, Enter captures
    python -m team_solution.calibrate solve data/calib/<run> # desk: solve again from frames
    python -m team_solution.calibrate capture --sim          # rehearse on SimHardware

``--square`` / ``--marker``: the sizes MEASURED on your print (m). They set the scale of
everything: a print 2 % too small gives camera positions 2 % wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from team_solution import calibration as cal
from team_solution.geometry import posture_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

OUT = Path("data/calib")
RESULT = Path("data/hand_eye.json")
# A trustworthy result for grasping (wrist camera, board ~0.5 m away).
GOOD_MM, GOOD_DEG = 3.0, 0.5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="team_solution.calibrate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--cols", type=int, default=7, help="squares across (default 7)")
    ap.add_argument("--rows", type=int, default=5, help="squares down (default 5)")
    ap.add_argument("--square", type=float, default=0.035, help="square side, m, MEASURED")
    ap.add_argument("--marker", type=float, default=0.026, help="marker side, m, MEASURED")
    ap.add_argument("--dictionary", default="DICT_5X5_100", help="ArUco dictionary (OpenCV name)")
    ap.add_argument("--out", type=Path, default=RESULT, help=f"result (default {RESULT})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("board", help="write the board image to print")

    cap = sub.add_parser("capture", help="capture views (robot or you move), then solve")
    cap.add_argument("--url", default="http://localhost:8080")
    cap.add_argument("--sim", action="store_true", help="SimHardware with a virtual board")
    cap.add_argument("--manual", action="store_true", help="you move the robot; Enter captures")
    cap.add_argument("--speed", type=float, default=0.03, help="m/s between views (0.03)")
    cap.add_argument("--angle", type=float, default=20.0, help="tilt per view, deg (20)")
    cap.add_argument("--settle", type=float, default=0.5, help="s to wait before a frame")

    sol = sub.add_parser("solve", help="solve from saved frames (ours or GUI 'Save frame')")
    sol.add_argument("frames", type=Path)

    args = ap.parse_args(argv)
    board = cal.Board(args.cols, args.rows, args.square, args.marker, args.dictionary)
    if args.cmd == "board":
        return _board(board)
    if args.cmd == "solve":
        from team_solution.sim_hw import _load_replay

        frames = _load_replay(args.frames)
        for f, meta in zip(frames, sorted(args.frames.glob("*_meta.json")), strict=True):
            f["name"] = meta.name[: -len("_meta.json")]
        return _solve(frames, board, args.out)
    return _capture(args, board)


# ---------------------------------------------------------------- board


def _board(board: cal.Board) -> int:
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "board.png"
    Image.fromarray(board.image(dpi=300)).save(path, dpi=(300, 300))
    w, h = board.cols * board.square * 1000, board.rows * board.square * 1000
    print(
        f"{path}: {board.cols} x {board.rows} squares of {board.square * 1000:.0f} mm "
        f"({w:.0f} x {h:.0f} mm + 10 mm margin), {board.dictionary}"
    )
    print("Print at 100 % / 'actual size' (NOT 'fit to page'), on matte paper, then MEASURE")
    print("a square and a marker with a calliper and pass them: --square 0.0351 --marker 0.0262")
    return 0


# ---------------------------------------------------------------- capture


def _capture(args, board: cal.Board) -> int:
    hw = _sim(board) if args.sim else HardwareClient(args.url)
    run = OUT / time.strftime("%Y%m%d_%H%M%S")
    frames: list[dict] = []

    def grab(label: str) -> bool:
        time.sleep(0 if args.sim else args.settle)  # wrist camera: still before the frame
        f = hw.rgbd()
        f["name"] = f"{len(frames):02d}"
        _save_frame(run, f)
        t, info = cal.detect_board(f["color"], f["intrinsics"], board)
        if t is None:
            print(f"  {label}: frame {f['name']} saved, board NOT found: {info['why']}")
            return False
        frames.append(f)
        print(
            f"  {label}: frame {f['name']}: {info['corners']} corners, "
            f"{t[2, 3]:.2f} m away, reprojection {info['reproj_px']:.2f} px"
        )
        return True

    print(f"saving frames to {run}/")
    if args.manual:
        print("Move the robot (pendant / GUI) so the camera sees the whole board, then Enter.")
        print("Vary the tilt (+-10-20 deg about different axes), not only the position. q = solve.")
        while input(f"[{len(frames)} good views] Enter = capture, q = solve: ").strip() != "q":
            grab("view")
    else:
        start = hw.tcp_posture()
        print("Start pose: camera sees the whole board, ~0.4-0.7 m away. Hand on the e-stop.")
        if not grab("start"):
            print("Board not seen from the start pose: move so it is centred, and retry.")
            return 1
        t_cam_board, _ = cal.detect_board(frames[0]["color"], frames[0]["intrinsics"], board)
        distance = float(np.linalg.norm(t_cam_board[:3, :3] @ board.center() + t_cam_board[:3, 3]))
        views = cal.pivot_views(start, distance, args.angle)[1:]
        box = hw.info().get("limits", {}).get("workspace")
        if box and (why := _outside(start, box)):
            print(f"The START pose is outside the server's workspace: {why}.")
            print("The server refuses every move from here; the robot was not moved. Either")
            z_min = box["z"][0] + 0.05
            print(f"raise the board (e.g. on a stable box) so the TCP stays >= {z_min:.2f} m,")
            print("or capture with `make calib-manual` (you move the robot with the pendant).")
            return 1
        ok = [v for v in views if not (box and _outside(v, box))]
        if box and len(ok) < len(views):
            print(f"{len(views) - len(ok)} views outside the workspace, skipped (not sent)")
        print(f"{len(ok)} views around the board, {args.speed} m/s, straight lines")
        moved = False
        try:
            for i, view in enumerate(ok, 1):
                try:
                    hw.move_posture(view, linear=True, speed=args.speed)
                except HardwareError as err:
                    print(f"  view {i}: refused by the server, skipped: {err.detail}")
                    continue
                moved = True
                grab(f"view {i}/{len(ok)}")
        finally:
            if moved:
                print("back to the start pose")
                try:
                    hw.move_posture(start, linear=True, speed=args.speed)
                except HardwareError as err:
                    print(f"could NOT return to the start pose: {err.detail}. Move it by hand.")
    if len(frames) < 3:
        print(f"only {len(frames)} views with the board: need >= 3 (better 12+)")
        return 1
    return _solve(frames, board, args.out, truth=getattr(hw, "truth", None))


def _outside(posture, box: dict) -> str | None:
    """Why a TCP posture is outside the server's workspace box, or None."""
    for i, axis in enumerate("xyz"):
        lo, hi = box[axis]
        if not lo <= posture[i] <= hi:
            return f"TCP {axis} = {posture[i]:.3f} m, allowed [{lo}, {hi}] m"
    return None


def _save_frame(folder: Path, f: dict) -> None:
    """Same files as the GUI's *Save frame*, so `solve` and `make sim --replay` read them."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f["name"]
    Image.fromarray(f["color"]).save(f"{stem}_color.png")
    Image.fromarray(f["depth"].astype(np.uint16)).save(f"{stem}_depth.png")
    meta = {k: v for k, v in f.items() if k not in ("color", "depth", "name")}
    Path(f"{stem}_meta.json").write_text(json.dumps(meta, default=_json) + "\n")


def _json(x):
    return x.tolist() if isinstance(x, np.ndarray) else float(x)


# ---------------------------------------------------------------- solve


def _solve(frames: list[dict], board: cal.Board, out: Path, truth=None) -> int:
    try:
        result, report = cal.solve_frames(frames, board)
    except ValueError as err:
        print(f"cannot solve: {err}")
        return 1
    for r in report:
        if "why" in r:
            print(f"  frame {r['frame']}: skipped, {r['why']}")
        elif r.get("depth_minus_pose_mm") is not None and abs(r["depth_minus_pose_mm"]) > 15:
            print(
                f"  frame {r['frame']}: depth and board pose differ by "
                f"{r['depth_minus_pose_mm']:.0f} mm (glare? board size wrong?)"
            )
    x = np.asarray(result["extrinsics"])
    frame_name = "flange" if result["mount"] == "wrist" else "base"
    print(f"\n{result['mount']} camera, {result['views']} views, method {result['method']}")
    print(f"camera in the {frame_name} frame: xyz = {np.round(x[:3, 3] * 1000, 1)} mm")
    print(
        f"board pose spread over all views: {result['spread_mm']:.1f} mm, "
        f"{result['spread_deg']:.2f} deg"
    )
    print(f"  (RMS {result['rms_mm']:.1f} mm, {result['rms_deg']:.2f} deg)")
    for d in result.get("dropped", []):
        print(f"  frame {d['frame']} left out: {d['mm']:.1f} mm, {d['deg']:.2f} deg off (blur?)")
    if "vs_server" in result:
        d = result["vs_server"]
        print(f"vs the server's extrinsics: {d['mm']:.1f} mm, {d['deg']:.2f} deg")
    if truth is not None:
        mm, deg = cal.compare(truth, x)
        print(f"vs the simulated truth: {mm:.1f} mm, {deg:.2f} deg")
    good = result["spread_mm"] <= GOOD_MM and result["spread_deg"] <= GOOD_DEG
    print(
        "GOOD"
        if good
        else f"NOT GOOD (want <= {GOOD_MM} mm, {GOOD_DEG} deg): "
        "more views, larger tilts, board flat and fixed, measured sizes?"
    )
    cal.save(result, out)
    print(f"saved {out}")
    return 0 if good else 2


# ---------------------------------------------------------------- simulation


def _sim(board: cal.Board):
    """SimHardware with a camera 10 cm ahead of the flange and a board on the table below it."""
    from team_solution.sim_hw import SimHardware

    hw = SimHardware()
    t_flange_cam = posture_to_matrix([0.02, -0.06, 0.10, 0.0, 0.0, 0.05])
    t_base_cam = posture_to_matrix(hw.rgbd()["flange_posture"]) @ t_flange_cam
    t_cam_board = np.eye(4)
    t_cam_board[:3, 3] = [-board.center()[0], -board.center()[1], 0.55]
    t_base_board = t_base_cam @ t_cam_board  # fixed on the table from now on
    rgbd = hw.rgbd

    def rgbd_with_board():
        f = rgbd()
        t_cam = posture_to_matrix(f["flange_posture"]) @ t_flange_cam
        f["color"], f["depth"] = cal.render_board(
            board, f["intrinsics"], np.linalg.inv(t_cam) @ t_base_board
        )
        return f

    hw.rgbd, hw.truth = rgbd_with_board, t_flange_cam
    print("SIM: virtual board 0.55 m in front of the camera; no robot moves")
    return hw


if __name__ == "__main__":
    sys.exit(main())
