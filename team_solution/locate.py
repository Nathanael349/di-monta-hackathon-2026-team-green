"""
Test the localisation on the robot: from wherever you've moved the arm (teleop), find the
cabinet in the wrist D455's depth (ICP of its CAD) and, if you ask, look again from close to
the knob and push the knob, as the door task does.

    python -m team_solution.locate --url http://localhost:8080          # look only, no motion
    python -m team_solution.locate --near                               # + refit from close
    python -m team_solution.locate --near --push                        # + push the knob
    python -m team_solution.locate --replay data/locate/<time>/far      # at the desk, no robot

(``make locate LOCATE_ARGS="--near --push"``.) Every motion asks first (Enter = go, anything
else = stop) and runs at ``--scale`` (default 0.1) of the door task's speeds.

What it shows, for each fit: where the cabinet is against the CAD (``door.cabinet_shift``: the
numbers ``door.CHECKED`` limits), the fit's rms and inlier fraction, whether the door task would
accept it, and the knob in the base frame. It writes ``data/locate/<time>/``: ``overlay_*.png``
(the fitted CAD on the colour image where the camera sees it: green where the measured depth
agrees within 1.5 cm, red where not, the knob yellow; mostly green, sitting on the cabinet:
camera model, hand-eye and fit agree), ``fit.json``, and with ``--record`` the frames
of each look (``far/``, ``near/``), replayable with ``--replay``.

The camera: the colour intrinsics the server sends with each frame (depth is aligned to
colour), the hand-eye from the server (``extrinsics``), else ``data/hand_eye.json``, else our
slot-10.12. calibration (``cabinet.CALIBRATED_T_FLANGE_CAM``); it says which. Lens distortion
isn't applied (the D455's colour coefficients are near 0).

Before ``--push``: the arm first goes home with a plain joint move from where you left it, NOT
collision-checked: teleop it somewhere with a free way home, and watch. From home, the push is
the door task's checked plan. Afterwards it goes back home the way it came (checked).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from team_solution import cabinet, intake
from team_solution.door import (
    CELL_FILE,
    CHECKED,
    HOME,
    POP_DEG,
    SLOW,
    SPEED,
    DoorCell,
    DoorError,
    Stage,
    _check,
    _ik,
    _truth,
    cabinet_offset,
    cabinet_shift,
    check_range,
    plan_open,
    plan_push,
)
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.perceive import KNOB_VIEW, _look_at
from team_solution.viz import Viz, VizLogHandler

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/locate"
FRAMES = 3  # depth frames merged per look
AGREE = 0.015  # m: the overlay's green, the CAD this close to the measured depth


# ---------------------------------------------------------------- looking


def capture(hw, frames: int = FRAMES) -> list[dict]:
    """``frames`` frames from where the camera is (the arm still)."""
    return [hw.rgbd() for _ in range(frames)]


def cloud_of(frames: list[dict]) -> np.ndarray:
    return cabinet.voxel_down(np.vstack([cabinet.depth_cloud(f) for f in frames]))


def fit(frames, cad, cell, t0=None, near=None, guess=None, wide=False, planar=False,
        use_intake=False) -> dict:  # fmt: skip
    """The cabinet in ``frames``: ``{"t", "rms", "inliers", "shift", "accepted", "knob"}``.
    ``use_intake``: start from the intake's circle (``team_solution.intake``), then a planar ICP;
    its per-frame finds go in ``"intake"``."""
    cloud = cloud_of(frames)
    found, along = None, None
    if use_intake and t0 is None:
        found = [r for r in (intake.find_intake(f, cell, guess) for f in frames) if r is not None]
        if found:
            t0 = intake.pose_from_intake(cell, [r["centre"] for r in found],
                                         [r["normal"] for r in found])  # fmt: skip
            planar = True
            along = t0[:3, :3] @ cell.door_frame(0.0)[1][:, 2]  # ICP: only the distance, turn
            off = np.round(np.median([r["from_cad_mm"] for r in found], 0))
            log.info("intake: found in %d of %d frames; from the CAD: %s mm", len(found),
                     len(frames), off)  # fmt: skip
        else:
            log.warning("intake: not found in any frame; ICP alone")
    t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell, t0=t0, near=near, guess=guess,
                                       wide=wide, planar=planar, along=along)  # fmt: skip
    try:
        check_range(cell, t)
        accepted = ""
    except DoorError as err:
        accepted = str(err)
    out = {
        "t": t,
        "rms_mm": rms * 1000,
        "inliers": frac,
        "points": len(cloud),
        "shift": cabinet_shift(cell, t),
        "accepted": accepted,
        "knob": cell.moved(t).knob,
    }
    if found:
        out["intake"] = [{k: v for k, v in r.items() if k not in ("centre", "normal")}
                         | {"centre": r["centre"].tolist()} for r in found]  # fmt: skip
        out["intake_shift"] = cabinet_shift(cell, t0)
    return out


def report(what: str, r: dict) -> None:
    s = r["shift"]
    log.info("%s: %d points, rms %.1f mm, %.0f %% inliers", what, r["points"], r["rms_mm"],
             r["inliers"] * 100)  # fmt: skip
    log.info("  cabinet from the CAD: dx %+.1f mm, dy %+.1f mm, up %+.1f mm, turned %+.2f deg, "
             "leaning %+.2f deg away, %+.2f deg towards +x", s["dx_m"] * 1000, s["dy_m"] * 1000,
             s["up_m"] * 1000, s["turn_deg"], s["lean_away_deg"], s["lean_x_deg"])  # fmt: skip
    log.info("  knob at %s mm (base frame)", np.round(r["knob"] * 1000, 1))
    if r["accepted"]:
        log.warning("  the door task would REFUSE it: %s", r["accepted"])
    else:
        log.info("  within the checked range (door.CHECKED): the door task would accept it")
    if r["rms_mm"] > 8 or r["inliers"] < 0.3:
        log.warning("  a poor fit (rms > 8 mm or < 30 %% inliers): check the overlay image")


# ---------------------------------------------------------------- showing


def overlay(frame: dict, cad: cabinet.CabinetCad, cell: DoorCell, t, path: Path) -> float:
    """
    The fitted CAD on the frame's colour image, where the camera can see it: green where the
    measured depth agrees within ``AGREE`` (m), red where it doesn't, the knob yellow. Returns
    the green share: a fit that sits on the cabinet is mostly green; a wrong hand-eye, camera
    model or fit shows red, shifted from the cabinet.
    """
    from PIL import Image

    img = np.array(frame["color"], copy=True).astype(float)
    to_cam = np.linalg.inv(cabinet.frame_flange(frame) @ cabinet.flange_cam(frame))
    moved = cell.moved(t)
    door, _ = cad.door_in_base(moved)
    model = np.vstack([cad.body @ t[:3, :3].T + t[:3, 3], door])[::2]
    knob = door[np.linalg.norm(door - moved.knob, axis=1) < 0.05]
    k, depth = frame["intrinsics"], frame["depth"].astype(float) * frame["depth_scale"]
    h, w = depth.shape

    def pixels(pts):
        p = pts @ to_cam[:3, :3].T + to_cam[:3, 3]
        p = p[p[:, 2] > 0.1]
        u = np.round(p[:, 0] / p[:, 2] * k["fx"] + k["cx"]).astype(int)
        v = np.round(p[:, 1] / p[:, 2] * k["fy"] + k["cy"]).astype(int)
        ok = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
        return u[ok], v[ok], p[ok, 2]

    def paint(u, v, colour, alpha=0.7):
        for du in (0, 1):
            for dv in (0, 1):
                img[v + dv, u + du] = (1 - alpha) * img[v + dv, u + du] + alpha * np.array(colour)

    u, v, z = pixels(model)
    seen = depth[v, u]
    visible = (seen > 0) & (z < seen + 0.03)  # not behind something the camera sees
    good = visible & (np.abs(z - seen) <= AGREE)
    paint(u[good], v[good], (0, 220, 0))
    paint(u[visible & ~good], v[visible & ~good], (255, 0, 0))
    ku, kv, _ = pixels(knob)
    paint(ku, kv, (255, 230, 0), alpha=0.9)
    Image.fromarray(img.astype(np.uint8)).save(path)
    share = float(good.sum() / max(1, visible.sum()))
    log.info("  overlay: %s (%.0f %% of the visible CAD on the measured depth)", path, share * 100)
    return share


def record(frames: list[dict], folder: Path, name: str) -> None:
    """The frames as the GUI's *Save frame* writes them (``SimHardware(replay=folder)``)."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        stem = folder / f"{name}_{i}"
        Image.fromarray(np.asarray(f["color"], np.uint8)).save(f"{stem}_color.png")
        Image.fromarray(np.asarray(f["depth"], np.uint16)).save(f"{stem}_depth.png")
        meta = {k: v for k, v in f.items() if k not in ("color", "depth")}
        Path(f"{stem}_meta.json").write_text(json.dumps(meta, default=_json))


def _json(v):
    return v.tolist() if isinstance(v, np.ndarray) else float(v)


# ---------------------------------------------------------------- moving


def _ask(step: str) -> None:
    answer = input(f"next: {step}. Enter = go, anything else = stop > ")
    if answer.strip():
        raise DoorError(f"stopped before: {step}")


def _go_home(hw, speed: float) -> None:
    q = hw.joints()
    if np.abs(np.subtract(q, HOME)).max() < 1e-3:
        return
    _ask("home: a joint move from where the arm is, NOT collision-checked. Watch it")
    _check(hw.move_joints(HOME, speed=speed), "home")


def _run(hw, stage: Stage, speed: float) -> None:
    _ask(stage.name)
    if stage.kind == "joints":
        _check(hw.move_joints(stage.waypoints[0], speed=speed), stage.name)
    else:
        _check(hw.move_path(stage.waypoints, speed=speed), stage.name)


def back_home(push: list[Stage], pop_deg: float = POP_DEG) -> Stage:
    """After the push: back to the knob's approach pose, then home, the way it came (the
    reverse of "to the knob"), the door ajar."""
    k0 = push[0].waypoints[0]
    return Stage("back home", "path", [k0, HOME], [pop_deg] * 3)


# ---------------------------------------------------------------- the test


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.locate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--replay", help="recorded frames (--record) instead of the camera: no robot")
    ap.add_argument("--frames", type=int, default=FRAMES, help="depth frames merged per look")
    ap.add_argument("--guess", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="where you think the cabinet is against the CAD (door.cabinet_offset): "
                         "ICP starts there")  # fmt: skip
    ap.add_argument("--wide", action="store_true", help="search +-30 cm, +-30 deg (slower)")
    ap.add_argument("--planar", action="store_true",
                    help="fit only the turn and the horizontal shift (the cabinet on the floor): "
                         "for a camera close to the door (< 0.6 m)")  # fmt: skip
    ap.add_argument("--intake", action="store_true",
                    help="start from the round bottle intake seen in colour (then --planar): "
                         "for a close view where the depth sees mostly flat panel")  # fmt: skip
    ap.add_argument("--near", action="store_true", help="then move close to the knob and refit")
    ap.add_argument("--push", action="store_true", help="then push the knob (implies --near)")
    ap.add_argument("--scale", type=float, default=0.1, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--record", action="store_true", help="save the frames (a few MB a look)")
    ap.add_argument("--out", type=Path, help="where to write (default data/locate/<time>)")
    ap.add_argument("--viz", metavar="SPEC", help="a live 3D view (Rerun): web[:port], "
                    "save:<file.rrd>, spawn, connect[:url]; see team_solution/viz.py")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 < args.scale <= 1:
        ap.error("--scale must be in (0, 1]")
    out = args.out or OUT / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    viz = Viz(args.viz, "team_green_locate")
    if viz.on:
        logging.getLogger().addHandler(VizLogHandler(viz))
    try:
        return run(args, out, viz)
    except (DoorError, HardwareError, ValueError) as err:
        log.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
    finally:
        viz.stop()
        viz.hold()


def run(args, out: Path, viz: Viz | None = None) -> int:
    if args.replay:
        from team_solution.sim_hw import SimHardware

        hw = SimHardware(replay=args.replay, realtime=False)
        if args.near or args.push:
            raise ValueError("--replay only looks: no --near or --push")
    else:
        hw = HardwareClient(args.url)
    cell, cad = DoorCell.load(), cabinet.CabinetCad.load(CELL_FILE)
    fast, slow = SPEED * args.scale, SLOW * args.scale
    results: dict = {}
    viz = viz or Viz()
    viz.setup(cell)
    viz.follow(hw)

    # 1. from where the arm is
    frames = capture(hw, len(hw._frames) if args.replay else args.frames)
    t_fc, source = cabinet.hand_eye_source(frames[0])
    log.info("camera: %dx%d, fx %.1f fy %.1f cx %.1f cy %.1f; hand-eye from %s",
             frames[0]["intrinsics"]["width"], frames[0]["intrinsics"]["height"],
             frames[0]["intrinsics"]["fx"], frames[0]["intrinsics"]["fy"],
             frames[0]["intrinsics"]["cx"], frames[0]["intrinsics"]["cy"], source)  # fmt: skip
    if args.record:
        record(frames, out / "far", "far")
    guess = cabinet_offset(cell, *args.guess) if args.guess else None
    far = fit(frames, cad, cell, guess=guess, wide=args.wide, planar=args.planar,
              use_intake=args.intake)  # fmt: skip
    report("cabinet, from here", far)
    far["overlay_agree"] = overlay(frames[0], cad, cell, far["t"], out / "overlay_far.png")
    _show(viz, "far", frames, t_fc, far, out / "overlay_far.png")
    results["far"] = far
    t = far["t"]

    # 2. from close to the knob
    if args.near or args.push:
        knob = far["knob"]
        q_near = _ik([_look_at(knob + KNOB_VIEW, knob, t_fc)], hw.joints())[0]
        _ask(f"look at the knob from 0.5 m: a joint move to {np.round(q_near, 2).tolist()}, "
             "NOT collision-checked. Watch it")  # fmt: skip
        _check(hw.move_joints(q_near, speed=fast), "knob view")
        frames = capture(hw, args.frames)
        if args.record:
            record(frames, out / "near", "near")
        near = fit(frames, cad, cell, t0=t, near=knob, planar=args.planar)
        moved = np.linalg.norm(near["knob"] - knob) * 1000
        report(f"cabinet, at the knob (knob moved {moved:.1f} mm from the first fit)", near)
        near["overlay_agree"] = overlay(frames[0], cad, cell, near["t"], out / "overlay_near.png")
        _show(viz, "near", frames, t_fc, near, out / "overlay_near.png")
        results["near"] = near
        t = near["t"]

    _save(out, results)

    # 3. push the knob, as the door task does
    if args.push:
        check_range(cell, t)  # the door task's guard: outside, it stops here
        plan_open(cell, POP_DEG, cabinet=t)  # don't unlatch a door the task can't then open
        push = plan_push(cell, cabinet=t)
        viz.stages([*push, back_home(push)])
        _go_home(hw, fast)
        for stage in push:
            _run(hw, stage, fast if stage.kind == "joints" else slow)
        truth = _truth(hw)
        if truth is not None:
            log.info("door (sim only, true): %s", truth)
        else:
            log.info("pushed: did the door pop? (it should stand ~10 deg ajar)")
        _run(hw, back_home(push), fast)
        viz.cabinet(t, POP_DEG if truth is None else truth["deg"], "pushed")
    log.info("written to %s", out)
    return 0


def _show(viz: Viz, what: str, frames, t_fc, r: dict, overlay_png: Path) -> None:
    """The look on the 3D view: the camera, its images and cloud, the fit, the overlay."""
    if not viz.on:
        return
    from PIL import Image

    viz.camera(frames[0], t_fc, cloud_of(frames))
    viz.fit(what, r)
    viz.image(f"overlay_{what}", Image.open(overlay_png).convert("RGB"))


def _save(out: Path, results: dict) -> None:
    keep = {k: {**v, "t": v["t"].tolist(), "knob": v["knob"].tolist()} for k, v in results.items()}
    keep["checked_range"] = CHECKED
    (out / "fit.json").write_text(json.dumps(keep, indent=1, default=_json))


if __name__ == "__main__":
    sys.exit(main())
