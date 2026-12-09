"""
Collect frames along a sideways sweep, then locate the cabinet from all of them. Teach two
points in the GUI (default names ``po1`` and ``po2``) a little apart (10-30 cm) with the
camera on the machine's front, 0.5-1 m off. Then:

    python -m team_solution.sweep --url http://localhost:8080                  # po1 -> po2
    python -m team_solution.sweep --from po1 --to po2 --stops 7 --viz web
    python -m team_solution.sweep --no-fit                                     # only collect
    python -m team_solution.sweep --no-fit --continuous   # one slow move, frames all the way
    python -m team_solution.sweep --replay data/sweep/<time>                   # at the desk

(``make sweep SWEEP_ARGS=...``.) It asks once, then: a joint move to ``po1``, then ``--stops``
stops on the straight joint line to ``po2``; at each the arm stands still and ``--frames``
frames are taken. **Joint moves, NOT collision-checked:** teach both points with free space
between them, keep a hand on the e-stop, and watch. Speed: ``--scale`` (default 0.1) of the
door task's.

It writes ``data/sweep/<time>/``: every frame (``frames/``, as the GUI's *Save frame*, with the
hand-eye it used in each frame's meta, so the folder replays as it was), ``points.json`` (the
two points), ``fit.json`` (the intake in each frame, the fit and the door task's verdict) and
overlays of the fit on the first, middle and last stop. Zip the folder and bring it to the desk;
``--replay`` fits it again without the robot.

The fit: the round bottle intake in each frame (``team_solution.intake``), median over all
stops, then ICP of the CAD on the depth of all stops together, only the distance and the
turn free (the flat panel can't pin the rest). With ``--icp``: ICP alone (``--planar``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from team_solution import cabinet
from team_solution.door import CELL_FILE, SPEED, DoorCell, DoorError, _check
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.locate import _ask, _json, fit, overlay, record, report
from team_solution.viz import Viz, VizLogHandler

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/sweep"
MAX_JOINT_STEP = 1.0  # rad: po1 -> po2 further than this in any joint is refused (not a sweep)
SETTLE = 0.5  # s: still before the frames
SLOW = 0.03  # rad/s: the continuous sweep (po1 -> po2: ~30 s)
EVERY = 0.3  # s: at most one frame this often while moving (~1.5 MB a frame)
MAX_FRAMES = 400
# taught in the GUI on 9.12 (slot 9:15): used when the GUI has no point of that name
TAUGHT = {
    "po1": np.radians([84.6, -96.7, 110.8, -8.3, 73.0, 6.9]).tolist(),
    "po2": [0.6276, -1.4106, 1.6563, 0.0381, 0.3498, -0.1171],
}


def stops(q1, q2, n: int) -> list[list[float]]:
    """``n`` joint positions from ``q1`` to ``q2``, both included."""
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    return [(q1 + (q2 - q1) * i / max(n - 1, 1)).tolist() for i in range(n)]


def collect(hw, q1, q2, n: int, frames: int, speed: float, out: Path, viz: Viz) -> list[dict]:
    """The sweep: to ``q1``, then the ``n`` stops; ``frames`` frames at each, recorded."""
    big = float(np.abs(np.subtract(q2, q1)).max())
    if big > MAX_JOINT_STEP:
        raise DoorError(f"the two points are {big:.2f} rad apart in a joint (> {MAX_JOINT_STEP}):"
                        " teach them closer, a sideways step")  # fmt: skip
    _ask(f"sweep: a joint move to the first point, then {n} stops to the second, NOT "
         "collision-checked. Watch it, hand on the e-stop")  # fmt: skip
    taken = []
    for i, q in enumerate(stops(q1, q2, n)):
        _check(hw.move_joints(q, speed=speed), f"stop {i + 1}/{n}")
        time.sleep(SETTLE)
        shots = [hw.rgbd() for _ in range(frames)]
        t_fc, _ = cabinet.hand_eye_source(shots[0])
        for f in shots:  # the hand-eye in the frames: the folder replays as it was
            if f.get("extrinsics") is None:
                f["extrinsics"] = np.asarray(t_fc).tolist()
            f["stop"] = i
        record(shots, out / "frames", f"stop{i:02d}")
        viz.camera(shots[0], t_fc, cabinet.depth_cloud(shots[0]))
        taken += shots
    return taken


def collect_moving(hw, q1, q2, speed: float, every: float, out: Path, viz: Viz,
                   max_frames: int = MAX_FRAMES) -> list[dict]:  # fmt: skip
    """
    To ``q1`` (stops there), then one slow joint move to ``q2`` at ``speed`` (rad/s), frames
    taken all the way, one each ``every`` s at most, until it arrives. Each frame keeps the
    joints the server stamped on it; ``joints_after`` and ``joint_velocities`` are read just
    after (how much it moved meanwhile: ``moved_rad``).
    """
    big = float(np.abs(np.subtract(q2, q1)).max())
    if big > MAX_JOINT_STEP:
        raise DoorError(f"the two points are {big:.2f} rad apart in a joint (> {MAX_JOINT_STEP})")
    _ask(f"continuous sweep: a joint move to the first point, then one slow move ({speed:g} "
         f"rad/s, ~{big / speed:.0f} s) to the second, frames all the way, NOT "
         "collision-checked. Watch it, hand on the e-stop")  # fmt: skip
    _check(hw.move_joints(q1, speed=max(speed, 0.1)), "to the first point")
    time.sleep(SETTLE)
    t_fc, _ = cabinet.hand_eye_source(hw.rgbd())
    _check(hw.move_joints(q2, speed=speed, wait=False), "start the sweep")
    taken, start, last = [], time.monotonic(), -1e9
    try:
        while len(taken) < max_frames:
            now = time.monotonic()
            if now - last < every:
                time.sleep(every - (now - last))
            last = time.monotonic()
            f = hw.rgbd()
            st = hw.state()
            if f.get("extrinsics") is None:
                f["extrinsics"] = np.asarray(t_fc).tolist()
            f["t_s"] = last - start
            f["joints_after"] = st["joints"]
            f["joint_velocities"] = st.get("joint_velocities")
            f["moved_rad"] = float(np.abs(np.subtract(st["joints"], f["joints"])).max())
            f["moving"] = bool(st.get("busy", True))
            i = len(taken)
            record([f], out / "frames", f"move{i:04d}")
            if i % 10 == 0:
                log.info(
                    "frame %d at %.1f s, moved %.4f rad during it", i, f["t_s"], f["moved_rad"]
                )
                viz.camera(f, t_fc)
            taken.append(f)
            if not st.get("busy", False) and len(taken) > 1:
                break
    except BaseException:
        hw.stop()
        raise
    motion = hw.motion()
    log.info("%d frames in %.1f s; the move: %s", len(taken), time.monotonic() - start,
             (motion or {}).get("status"))  # fmt: skip
    return taken


def analyse(frames: list[dict], out: Path, use_intake: bool, viz: Viz) -> dict:
    cell, cad = DoorCell.load(), cabinet.CabinetCad.load(CELL_FILE)
    r = fit(frames, cad, cell, planar=True, use_intake=use_intake)
    report(f"cabinet, from {len(frames)} frames", r)
    if "intake" in r:
        c = np.array([i["centre"] for i in r["intake"]])
        log.info("  intake centre over the frames: spread %s mm (std, base x y z)",
                 np.round(c.std(0) * 1000, 1))  # fmt: skip
    picks = sorted({0, len(frames) // 2, len(frames) - 1})
    r["overlay_agree"] = [overlay(frames[i], cad, cell, r["t"], out / f"overlay_{i:03d}.png")
                          for i in picks]  # fmt: skip
    viz.fit("sweep", {**r, "overlay_agree": float(np.mean(r["overlay_agree"]))})
    keep = {**r, "t": r["t"].tolist(), "knob": r["knob"].tolist(), "frames": len(frames)}
    (out / "fit.json").write_text(json.dumps(keep, indent=1, default=_json))
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.sweep", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--from", dest="start", default="po1", help="first point (GUI name)")
    ap.add_argument("--to", dest="end", default="po2", help="last point (GUI name)")
    ap.add_argument("--stops", type=int, default=7, help="stops from one to the other")
    ap.add_argument("--frames", type=int, default=2, help="frames at each stop")
    ap.add_argument("--scale", type=float, default=0.1, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--icp", action="store_true", help="ICP alone, not from the intake")
    ap.add_argument("--no-fit", action="store_true", help="only collect: record, don't fit")
    ap.add_argument(
        "--continuous",
        action="store_true",
        help="one slow move po1 -> po2, frames all the way (not at stops)",
    )
    ap.add_argument("--speed", type=float, default=SLOW, help="rad/s, --continuous")
    ap.add_argument("--every", type=float, default=EVERY, help="s between frames, --continuous")
    ap.add_argument("--replay", type=Path, help="a sweep's folder: fit it again, no robot")
    ap.add_argument("--out", type=Path, help="where to write (default data/sweep/<time>)")
    ap.add_argument("--viz", metavar="SPEC", help="a live 3D view: web[:port], save:<file>")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 < args.scale <= 1 or args.stops < 1 or args.frames < 1:
        ap.error("--scale in (0, 1], --stops and --frames >= 1")
    viz = Viz(args.viz, "team_green_sweep")
    if viz.on:
        logging.getLogger().addHandler(VizLogHandler(viz))
    try:
        viz.setup(DoorCell.load())
        if args.replay:
            from team_solution.sim_hw import SimHardware

            hw = SimHardware(replay=args.replay / "frames", realtime=False)
            frames = [hw.rgbd() for _ in range(len(hw._frames))]
            out = args.out or args.replay
        else:
            hw = HardwareClient(args.url)
            points = {p["name"]: p for p in hw.points()}
            for name in (args.start, args.end):
                if name not in points and name in TAUGHT:
                    log.info("%s: not in the GUI, the one taught on 9.12", name)
                    points[name] = {"name": name, "joints": TAUGHT[name]}
            missing = [n for n in (args.start, args.end) if n not in points]
            if missing:
                raise DoorError(f"no point named {missing} in the GUI (has: {sorted(points)})")
            out = args.out or OUT / time.strftime("%Y%m%d-%H%M%S")
            out.mkdir(parents=True, exist_ok=True)
            pair = [points[args.start], points[args.end]]
            (out / "points.json").write_text(json.dumps({"points": pair}, indent=1))
            viz.follow(hw)
            if args.continuous:
                frames = collect_moving(hw, pair[0]["joints"], pair[1]["joints"], args.speed,
                                        args.every, out, viz)  # fmt: skip
            else:
                frames = collect(hw, pair[0]["joints"], pair[1]["joints"], args.stops,
                                 args.frames, SPEED * args.scale, out, viz)  # fmt: skip
        out.mkdir(parents=True, exist_ok=True)
        if not args.no_fit:
            analyse(frames, out, not args.icp, viz)
        log.info("written to %s", out)
        return 0
    except (DoorError, HardwareError, ValueError) as err:
        log.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
    finally:
        viz.stop()
        viz.hold()


if __name__ == "__main__":
    sys.exit(main())
