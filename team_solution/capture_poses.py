"""
Move the arm to pose1 and pose2 (slot 10.12., ``data/session_20261210/poses.json``) and take
colour + depth frames with the wrist D455 at each, the arm standing still:

    python -m team_solution.capture_poses --url http://localhost:8080            # pose1, pose2
    python -m team_solution.capture_poses --scale 0.5 --frames 5
    python -m team_solution.capture_poses --order pose2 pose1
    python -m team_solution.capture_poses --order pose1 pose2 knob_view
    python -m team_solution.capture_poses --poses data/session_20261210/poses.json
    python -m team_solution.capture_poses --plan                                 # no motion

Every move asks first (Enter = go, anything else = stop) and runs at ``--scale`` (default 0.1)
of the door task's speed: 0.1, then 0.5, then 1. **Joint moves, NOT collision-checked.** The
first move goes from wherever the arm is: teleop it somewhere with a free way to the first pose,
keep a hand on the e-stop, and watch. The safe route is pose1 <-> pose2 <-> knob_view (pose1
straight to knob_view passes ~11 cm from the cabinet), so that step goes through pose2.

It writes ``data/captures/<time>/<pose>/``: ``<pose>_<i>_color.png`` (RGB), ``_depth.png``
(uint16, aligned to colour, x ``depth_scale`` = m) and ``_meta.json`` (intrinsics, joints, TCP,
the hand-eye), as the GUI's *Save frame* does, so each folder replays:
``python -m team_solution.locate --replay data/captures/<time>/pose1 --intake``. Plus
``poses.json``: the goal and the reached joints of each pose.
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
from team_solution.door import SPEED, DoorError, _check
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.locate import _ask, _json, record

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/captures"
FRAMES = 3  # frames per pose
STILL_DEG = 0.02  # deg: the arm counts as still when no joint moves more than this ...
STILL_S = 1.0  # s: ... for this long
STILL_TIMEOUT = 10.0  # s
# slot 10.12. (data/session_20261210/poses.json), rad
POSES = {
    "pose1": [1.8472564803107985, -1.8046704465621368, 1.3461724520632263,
              0.570024533701348, 1.9912461436003306, 1.7849482260146008],
    "pose2": [0.3735004599267865, -1.384744228532301, 1.211782099659663,
              -0.6445500927615059, -0.2993239667170275, 2.3886576142794396],
    "knob_view": [0.6085777425176082, -0.8604366198411944, 0.9209022223162648,
                  1.3432430766303423, 0.2938351255834082, 0.1597440698959982],
}  # fmt: skip
VIA = {("pose1", "knob_view"): "pose2", ("knob_view", "pose1"): "pose2"}  # the safe route


def load_poses(path: Path | None) -> dict[str, list[float]]:
    """``POSES``, or the joint lists (rad) of a ``poses.json`` like the session's."""
    if path is None:
        return dict(POSES)
    raw = json.loads(Path(path).read_text())
    poses = {k: [float(x) for x in v] for k, v in raw.items() if isinstance(v, list)}
    for name, q in poses.items():
        if len(q) != 6:
            raise ValueError(f"{path}: {name} has {len(q)} joints, not 6")
    return poses


def route(order: list[str]) -> list[tuple[str, bool]]:
    """The poses to visit: ``(name, capture?)``, with the safe route's detours (no capture)."""
    steps: list[tuple[str, bool]] = []
    for name in order:
        prev = steps[-1][0] if steps else None
        via = VIA.get((prev, name))
        if via:
            steps.append((via, False))
        steps.append((name, True))
    return steps


def wait_still(hw, still_deg: float = STILL_DEG, still_s: float = STILL_S,
               timeout: float = STILL_TIMEOUT) -> None:  # fmt: skip
    """Until no joint has moved more than ``still_deg`` for ``still_s`` (a sharp frame)."""
    start = time.monotonic()
    ref, since = np.asarray(hw.joints()), time.monotonic()
    while time.monotonic() - since < still_s:
        if time.monotonic() - start > timeout:
            log.warning("the arm isn't still after %.0f s: taking the frames anyway", timeout)
            return
        time.sleep(0.1)
        q = np.asarray(hw.joints())
        if np.degrees(np.abs(q - ref)).max() > still_deg:
            ref, since = q, time.monotonic()


def capture(hw, name: str, frames: int, out: Path) -> list[dict]:
    """``frames`` frames from here, the hand-eye put in each meta, written to ``out/name``."""
    shots = [hw.rgbd() for _ in range(frames)]
    t_fc, source = cabinet.hand_eye_source(shots[0])
    for f in shots:  # the hand-eye in the frames: the folder replays as it was
        if f.get("extrinsics") is None:
            f["extrinsics"] = np.asarray(t_fc).tolist()
        f["pose"] = name
    record(shots, out / name, name)
    depth = np.asarray(shots[0]["depth"])
    valid = depth > 0
    z = depth[valid] * shots[0]["depth_scale"] if valid.any() else np.array([np.nan])
    log.info("%s: %d frames %dx%d, depth valid %.0f %%, median %.2f m (hand-eye from %s) -> %s",
             name, len(shots), depth.shape[1], depth.shape[0], 100 * valid.mean(),
             float(np.median(z)), source, out / name)  # fmt: skip
    return shots


def run(hw, poses: dict, order: list[str], frames: int, speed: float, out: Path,
        plan_only: bool = False) -> dict:  # fmt: skip
    """To each pose of ``order`` (by the safe route), ``frames`` frames at each."""
    unknown = [n for n in order if n not in poses]
    if unknown:
        raise ValueError(f"no pose {unknown}; known: {sorted(poses)}")
    steps = route(order)
    q = np.asarray(hw.joints())
    log.info("now (deg): %s", np.round(np.degrees(q), 1).tolist())
    for name, take in steps:
        goal = np.asarray(poses[name])
        log.info("-> %-9s (deg) %s, largest joint change %.1f deg%s", name,
                 np.round(np.degrees(goal), 1).tolist(), np.degrees(np.abs(goal - q)).max(),
                 "" if take else "  (on the way, no frames)")  # fmt: skip
        q = goal
    if plan_only:
        return {}
    out.mkdir(parents=True, exist_ok=True)
    done: dict = {}
    for i, (name, take) in enumerate(steps):
        what = "the first move, from where the arm is" if i == 0 else "a joint move"
        _ask(f"{name}: {what}, at {speed:.2f} rad/s, NOT collision-checked. Watch it, "
             "hand on the e-stop")  # fmt: skip
        _check(hw.move_joints(list(poses[name]), speed=speed), name)
        if not take:
            continue
        wait_still(hw)
        reached = hw.joints()
        err = float(np.degrees(np.abs(np.subtract(reached, poses[name]))).max())
        if err > 0.5:
            raise DoorError(f"{name}: {err:.1f} deg from the goal after the move")
        capture(hw, name, frames, out)
        done[name] = {"goal": list(poses[name]), "reached": reached, "frames": frames}
        (out / "poses.json").write_text(json.dumps(done, indent=1, default=_json))
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--url", default="http://localhost:8080", help="the hardware server")
    ap.add_argument("--order", nargs="+", default=["pose1", "pose2"], metavar="POSE",
                    help="the poses to capture from, in order (pose1 pose2 knob_view)")  # fmt: skip
    ap.add_argument("--poses", type=Path, help="a poses.json (rad) instead of the built-in ones")
    ap.add_argument("--frames", type=int, default=FRAMES, help="frames per pose")
    ap.add_argument("--scale", type=float, default=0.1, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--out", type=Path, help="where to write (default data/captures/<time>)")
    ap.add_argument("--plan", action="store_true", help="only print the route, no motion")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 < args.scale <= 1 or args.frames < 1:
        ap.error("--scale in (0, 1], --frames >= 1")
    out = args.out or OUT / time.strftime("%Y%m%d-%H%M%S")
    try:
        poses = load_poses(args.poses)
        run(HardwareClient(args.url), poses, args.order, args.frames, SPEED * args.scale, out,
            plan_only=args.plan)  # fmt: skip
    except (DoorError, HardwareError, ValueError, urllib.error.URLError) as err:
        log.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
