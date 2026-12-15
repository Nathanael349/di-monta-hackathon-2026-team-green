"""
latch_workflow: the knob workflow, then the latch on the robot's table. In the sim for now
(``make latch-sim``); the robot's knob workflow (``knob_workflow``) is unchanged.

1. **The door onto the latch**: ``knob_workflow.run`` (the face, the search, the grip, the turn),
   the door pulled open to ``OPEN_DEG``: past the latch, its lower edge sliding over the block's
   angled face, pushing it down; behind the door it springs up. Then, still holding the knob,
   back to ``BACK_DEG``, stopped by the force when the door rests on the block's back
   (``knob.BACK_FORCE``); the magnet holds it, the bracket turned flat to it. Let go, home.
2. **The door's inner face from the latch's marker** (``LATCH_ARUCO``, on the block's angled
   face, on top): looked at from above where the latch should be (``LATCH_AT``), ~0.8 m off (the
   server keeps the TCP above z = 0.05 m). The block stands upright, its back flat on the door:
   the marker's pose is fitted with only its turn about the vertical free (``upright_marker``);
   the door's normal is the horizontal part of the marker's, and the door's face is
   ``LATCH_BACK`` behind the marker's centre.
3. **The TCP square to that face**: its z into it, ``ALIGN_GAP`` off it, ``ALIGN_UP`` above the
   marker (the first pose in reach).
4. **The nut and the module** (``module_jobs``; ``--no-jobs``: not): the door's pose from the
   face's plane and ICP's hinge; the nut off with the screw remover, the module off with the
   fork and laid on the bench.

    python -m team_solution.latch_workflow --url http://localhost:8082 --aruco
    make latch-sim                      the cell with the latch, and this against it

All of ``knob_workflow``'s options apply. ``--latch-only``: steps 2 and 3 alone (the door already
on the latch). Moves are joint moves, not collision-checked.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from team_solution import door as dt
from team_solution import knob, module_jobs, params
from team_solution import knob_workflow as kw
from team_solution.cabinet import flange_cam, frame_flange
from team_solution.door import CELL_FILE, HOME, DoorCell, DoorError
from team_solution.geometry import fk_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

LATCH_ARUCO = {"dict": "DICT_4X4_50", "id": 1, "side": 0.035}  # side: the black square, m
# where the latch's marker should be, base frame: its centre, its face's normal, and the way out
# of the door's inner face where the latch holds it (GUESS: the sim's, mujoco_cell.world
# base_latch_frame, fitted to 11.12.'s cabinet; measure it on the cell)
LATCH_AT = {
    "marker": [0.1839, -0.9455, -0.4446],
    "normal": [-0.4898, 0.1005, 0.866],
    "inward": [-0.9796, 0.201, 0.0],
}
LATCH_BACK = 0.036  # CAD: the marker's centre -> the block's back (on the door), across it
LATCH_LEAN = np.radians(60.0)  # CAD: the angled face from flat (its normal 30 deg off up)
OPEN_DEG = 110.0  # deg: at most: the opening ends once the force has felt the door past the
# latch (LatchFeel); --no-feel: this far (103 past the sim's latch)
BACK_DEG = 98.0  # deg: back towards this; the latch stops the door first
# feeling the latch (LatchFeel): the force holding the door back, against its trend
FEEL_FROM = 80.0  # deg: from here the door opens FEEL_STEP a chunk (the latch is beyond)
FEEL_STEP = 1.0  # deg: short chunks: the opening stops within one of the latch letting go
FEEL_RISE = 10.0  # N above the trend: the door pushing the latch (sim: 15-25; REAL: measure)
FEEL_TREND = 8.0  # deg: the trend is the median force over this before the look
FEEL_PAST = 1.0  # deg: on past where it let go, then the opening ends
LOOK_DIST = (0.70, 0.80, 0.60)  # m: the camera from the marker (high: the server's TCP stays
# above z = 0.05 m, the latch is ~0.45 m under the robot's base)
MIN_Z = 0.15  # m: the flange and the fingertips above this (base frame) at the looks
LOOK_SIDE = (0.0, 20.0, 35.0)  # deg: the view turned off the marker's normal, away from the door
ALIGN_GAP = 0.10  # m: the TCP off the door's inner face
ALIGN_UP = (0.70, 0.60, 0.80, 0.50, 0.90)  # m: the TCP above the marker, the first in reach
ALIGN_ALONG = (0.0, 0.10, -0.10, 0.20)  # m: along the face, away from the hinge
ALIGN_IN = 0.30  # m: the last of the way in, straight along the face's normal (from home first)
WHERE = ("white margin, trimmed to 7 mm round the square) and stick it flat on the latch's angled",
         "face (55 x 52 mm), in its middle, square to its edges.")  # fmt: skip


class LatchFeel:
    """
    ``open_by_knob``'s ``watch``: the latch felt in the force as the door opens. Each look gives
    the door's angle and the force holding it back (N, since shut, drift-corrected); its trend
    is the median over ``FEEL_TREND`` before. The door's edge on the block's angled face pushes
    it down: the force ``rise`` over the trend in two looks running (one: noise) = the latch met.
    It falls back under half that = the block let go (the door past it: it springs up behind).
    From ``start`` the door opens ``step`` a chunk; ``done`` ``past`` after it let go.
    """

    def __init__(self, rise: float = FEEL_RISE, start: float = FEEL_FROM,
                 step: float = FEEL_STEP, past: float = FEEL_PAST) -> None:  # fmt: skip
        self.rise, self.start, self.step, self.past = rise, start, step, past
        self.samples: list[tuple[float, float]] = []
        self.met = self.passed = self.base = None
        self.peak = (0.0, 0.0)  # (deg, N over the trend)
        self._run = 0

    def _trend(self, deg: float) -> float | None:
        before = [f for a, f in self.samples if deg - FEEL_TREND <= a < deg - 0.5]
        return float(np.median(before)) if len(before) >= 5 else None

    def sample(self, deg: float, force: float) -> None:
        if self.passed is not None:
            self.samples.append((deg, force))
            return
        base = self.base if self.met is not None else self._trend(deg)
        self.samples.append((deg, force))
        if base is None or deg < self.start - FEEL_TREND:
            return
        over = force - base
        if self.met is None:
            self._run = self._run + 1 if over > self.rise else 0
            if self._run >= 2:
                self.met, self.base = self.samples[-2][0], base
                log.info("the latch: the door meets it at %.1f deg (%+.0f N over %.0f)", self.met,
                         over, base)  # fmt: skip
        if self.met is not None:
            if over > self.peak[1]:
                self.peak = (deg, over)
            elif over < self.rise / 2:
                self.passed = deg
                log.info("the latch let go at %.1f deg (most %.0f N at %.1f): the door is past",
                         deg, self.peak[1], self.peak[0])  # fmt: skip

    def limit(self, deg: float, nxt: float) -> float:
        if deg < self.start - 1e-6:
            return min(nxt, self.start)
        return min(nxt, deg + self.step)

    def done(self, deg: float) -> bool:
        return self.passed is not None and deg >= self.passed + self.past - 1e-6

    def report(self) -> dict:
        r = lambda v: None if v is None else round(float(v), 1)  # noqa: E731
        return {"met_deg": r(self.met), "passed_deg": r(self.passed), "trend_n": r(self.base),
                "peak_deg": r(self.peak[0]) if self.met is not None else None,
                "peak_n": r(self.peak[1]) if self.met is not None else None,
                "samples": [(round(a, 2), round(f, 1)) for a, f in self.samples]}  # fmt: skip


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def views(marker, normal, inward, t_fc, seeds) -> list[tuple[str, list[float]]]:
    """Joints that put the camera before the marker: on its normal turned ``LOOK_SIDE`` towards
    the room (away from the door, lower; never towards it: the arm met the door there),
    ``LOOK_DIST`` out, the image upright or rolled."""
    out = []
    n, inward = _unit(normal), _unit(inward)
    for side in LOOK_SIDE:
        a = np.radians(side)
        v = _unit(np.cos(a) * n + np.sin(a) * inward)
        for dist in LOOK_DIST:
            for roll in (0.0, 90.0, -90.0, 180.0):
                up = np.array([0.0, 0.0, 1.0]) - v[2] * v
                r = np.radians(roll)
                up = np.cos(r) * _unit(up) + np.sin(r) * np.cross(v, _unit(up))
                t = knob.look_pose(np.asarray(marker, float), v, up, dist, t_fc)
                for seed in seeds:
                    try:
                        q = dt._solve(t, seed, "the latch's marker")
                    except DoorError:
                        continue
                    f = fk_matrix(q)
                    if min(f[2, 3], f[2, 3] + knob.TCP_Z * f[2, 2]) < MIN_Z:
                        continue
                    out.append((f"{side:.0f} deg aside, {dist:.2f} m, roll {roll:.0f}", q))
                    break
                if len(out) >= 2:
                    return out
    if not out:
        raise DoorError("no view of the latch's marker in reach")
    return out


def _marker_rot(yaw: float, k: int) -> np.ndarray:
    """The marker's rotation on the upright latch turned ``yaw`` (its ``inward`` at that angle
    about z), stuck turned ``k`` x 90 deg on the face: z out of it, x level (k = 0)."""
    inward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    n = np.cos(np.pi / 2 - LATCH_LEAN) * up + np.sin(np.pi / 2 - LATCH_LEAN) * inward
    x = np.cross(up, inward)
    r = np.column_stack([x, np.cross(n, x), n])
    c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
    return r @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def upright_marker(frame: dict, mk: kw.Marker, aruco: dict = LATCH_ARUCO) -> kw.Marker:
    """``mk`` fitted again, the latch upright: its face leans ``LATCH_LEAN``, so only its turn
    about the vertical and its place are free: those four fitted to the four corners (pixels),
    the way it was stuck (``k``) the one nearest ``mk``. At ~0.8 m (the marker ~28 px) the
    free pose's normal was off by up to 4 deg; this by well under 1."""
    from scipy.optimize import least_squares

    t_bc = frame_flange(frame) @ flange_cam(frame)
    r_cb, p_cb = t_bc[:3, :3].T, -t_bc[:3, :3].T @ t_bc[:3, 3]
    k_ = kw._k(frame["intrinsics"])
    h = aruco["side"] / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    yaw0 = float(np.arctan2(mk.n[1], mk.n[0]))
    k = min(range(4), key=lambda i: -np.trace(_marker_rot(yaw0, i).T @ mk.t[:3, :3]))

    def px(v) -> np.ndarray:
        pts = (_marker_rot(v[0], k) @ obj.T).T + v[1:]
        cam = (r_cb @ pts.T).T + p_cb
        uv = (k_ @ cam.T).T
        return (uv[:, :2] / uv[:, 2:]).ravel() - mk.corners.ravel()

    fit = least_squares(px, np.r_[yaw0, mk.centre], x_scale=[0.01, 0.005, 0.005, 0.005])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = _marker_rot(fit.x[0], k), fit.x[1:]
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    shift = _depth_shift(frame, t, t_bc)
    if shift is not None:
        t[:3, 3] += shift * t[:3, 2]
    log.info("the latch's marker, upright: %.2f deg about z (free: %.2f), %.2f px rms; the "
             "depth moved it %s mm along its normal", np.degrees(fit.x[0]), np.degrees(yaw0), rms,
             "-" if shift is None else f"{1000 * shift:+.1f}")  # fmt: skip
    return kw.Marker(t, mk.corners, mk.distance, mk.view_deg)


def _depth_shift(frame: dict, t, t_bc, shrink: float = 0.6, least: int = 20) -> float | None:
    """How far the marker's plane is off the depth (m, along its normal): the median over the
    depth's points inside the middle of its square (``shrink`` of it). Its size in the image
    (~28 px at 0.8 m) puts it ~3 % off in distance, the D455 ~0.5 %. ``None``: no depth."""
    depth = frame.get("depth")
    if depth is None:
        return None
    k = frame["intrinsics"]
    h = LATCH_ARUCO["side"] / 2 * shrink
    quad = (t[:3, :3] @ np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float).T).T
    cam = (quad + t[:3, 3] - t_bc[:3, 3]) @ t_bc[:3, :3]
    uv = cam[:, :2] / cam[:, 2:] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
    vv, uu = np.mgrid[max(lo[1], 0) : hi[1] + 1, max(lo[0], 0) : hi[0] + 1]
    inside = np.ones(uu.shape, bool)
    e1, e2 = uv[1] - uv[0], uv[2] - uv[1]
    turn = np.sign(e1[0] * e2[1] - e1[1] * e2[0])  # the corners' way round
    for a, b in zip(uv, np.roll(uv, -1, axis=0), strict=True):  # the quad's (convex) inside
        cross = (b[0] - a[0]) * (vv - a[1]) - (b[1] - a[1]) * (uu - a[0])
        inside &= cross * turn >= 0
    uu, vv = uu[inside], vv[inside]
    z = np.asarray(depth, float)[vv, uu] * frame.get("depth_scale", 0.001)
    ok = z > 0
    if ok.sum() < least:
        return None
    pts = np.column_stack([(uu[ok] - k["cx"]) * z[ok] / k["fx"],
                           (vv[ok] - k["cy"]) * z[ok] / k["fy"], z[ok]])  # fmt: skip
    pts = pts @ t_bc[:3, :3].T + t_bc[:3, 3]
    return float(np.median((pts - t[:3, 3]) @ t[:3, 2]))


def inner_face(mk: kw.Marker, inward_guess) -> tuple[np.ndarray, np.ndarray]:
    """The door's inner face from the latch's marker (``upright_marker``'s): (point on it, its
    normal out of it, to the latch). The block's back is upright and flat on the door: the
    normal is the horizontal part of the marker's."""
    inward = np.array([mk.n[0], mk.n[1], 0.0])
    if np.linalg.norm(inward) < 0.2:
        raise DoorError("the latch's marker faces straight up: is it on the angled face?")
    inward = _unit(inward)
    if inward @ np.asarray(inward_guess, float) < 0.5:
        raise DoorError(f"the latch's marker faces {np.round(inward, 2)}, not the way the latch "
                        f"was mounted ({np.round(inward_guess, 2)}): turned?")  # fmt: skip
    return mk.centre - LATCH_BACK * inward, inward


def look_at_latch(
    hw, speed: float, confirm, show: kw.Show, at: dict = LATCH_AT, aruco: dict = LATCH_ARUCO
) -> tuple[kw.Marker, np.ndarray, np.ndarray]:
    """Step 2: the marker seen (the first of ``views`` of where it should be that sees it),
    fitted upright (``upright_marker``), and the door's inner face (``inner_face``)."""
    t_fc = flange_cam(hw.rgbd())
    seeds = [hw.joints(), HOME, knob.FAR_SEED]
    mk = None
    for what, q in views(at["marker"], at["normal"], at["inward"], t_fc, seeds):
        confirm(f"look at the latch's marker ({what})")
        kw._to(hw, q, speed, "the latch's marker")
        frame = kw.undistorted(hw.rgbd())
        mk = kw.find_marker(frame, aruco)
        show.marker(frame, mk, "latch")
        if mk is not None:
            mk = upright_marker(frame, mk, aruco)
            break
        log.warning("no marker %d from %s", aruco["id"], what)
    if mk is None:
        raise DoorError(f"the latch's marker {aruco['id']} ({aruco['dict']}) isn't seen: is it "
                        f"on the latch's angled face, the door on the latch?")  # fmt: skip
    log.info("the latch's marker: %.2f m away, %.0f deg off square, at %s mm", mk.distance,
             mk.view_deg, np.round(1000 * mk.centre))  # fmt: skip
    p, inward = inner_face(mk, at["inward"])
    return mk, p, inward


def align(hw, p, inward, speed: float, confirm) -> tuple[list[float], np.ndarray]:
    """Step 3: the TCP square to the face (z into it), ``ALIGN_GAP`` off it, above the marker:
    the first of ``ALIGN_UP`` x ``ALIGN_ALONG`` in reach, the fingers closing across or up.
    There by home, ``ALIGN_IN`` further out, then straight in (a joint move there swept the
    arm through the door)."""
    up = np.array([0.0, 0.0, 1.0])
    along = _unit(np.cross(up, inward))
    inward = np.asarray(inward, float)
    for h in ALIGN_UP:
        for s in ALIGN_ALONG:
            tcp = np.asarray(p) + h * up + s * along + ALIGN_GAP * inward
            for fingers in (along, up):
                t = knob.tool_pose(tcp, inward, fingers)
                out = t.copy()
                out[:3, 3] += ALIGN_IN * inward
                for seed in (HOME, knob.FAR_SEED):
                    try:
                        q_out = dt._solve(out, seed, "out from the door's inner face")
                        way_in = knob._chain(knob.line(out, t), q_out, "in to the door's face")
                    except DoorError:
                        continue
                    confirm(f"the TCP square to the door's inner face (home, {100 * ALIGN_IN:.0f}"
                            f" cm out, then in), {100 * ALIGN_GAP:.0f} cm off it, {h:.2f} m above"
                            f" the marker")  # fmt: skip
                    kw._to(hw, HOME, speed, "home")
                    kw._to(hw, q_out, speed, "out from the door's inner face")
                    knob._path(hw, way_in, speed / 2, "in, square to the door's inner face")
                    knob._still(hw)
                    return way_in[-1], tcp
    raise DoorError("square to the door's inner face: out of reach")


def run(hw, cell: DoorCell, *, latch_only: bool = False, open_deg: float = OPEN_DEG,
        back_deg: float = BACK_DEG, scale: float = 1.0, confirm=None, feel: bool = True,
        show: kw.Show | None = None, jobs: bool = True, **knob_args) -> dict:  # fmt: skip
    """The whole workflow (the module's doc). ``knob_args``: ``knob_workflow.run``'s. ``jobs``:
    then the nut and the module (``module_jobs``) from the door's pose."""
    show = show or kw.Show()
    ask = confirm or (lambda step: None)

    def step(text: str) -> None:
        show.step(text)
        ask(text)

    out: dict = {}
    if not latch_only:
        watch = LatchFeel() if feel else None
        out["knob"] = kw.run(hw, cell, scale=scale, end_deg=open_deg, back_deg=back_deg,
                             confirm=ask, show=show, watch=watch, **knob_args)  # fmt: skip
        if watch is not None:
            felt = out["knob"]["task"]["watch"]
            out["latch_samples"] = felt.pop("samples")  # (deg, N) as the door opened
            out["latch_felt"] = felt
            if felt["passed_deg"] is None:
                log.warning("the latch wasn't felt by %.0f deg (met: %s): is it there?",
                            open_deg, felt["met_deg"])  # fmt: skip
    hw = kw.Shown(hw, show)
    fast = knob.SPEED * scale
    if latch_only:
        step("home, gripper open")
        kw._to(hw, HOME, fast, "home")
        dt._check(hw.gripper("open"), "gripper open")
    mk, p, inward = look_at_latch(hw, fast, step, show)
    out["latch_marker"] = np.round(mk.centre, 4).tolist()
    out["inner_face"] = {"point": np.round(p, 4).tolist(), "normal": np.round(inward, 4).tolist()}
    yaw = float(np.degrees(np.arctan2(inward[1], inward[0])))
    log.info("the door's inner face: through %s mm, its normal %s (%.1f deg about z)",
             np.round(1000 * p), np.round(inward, 3), yaw)  # fmt: skip
    show.inner_face(p, inward)
    q, tcp = align(hw, p, inward, fast, step)
    show.inner_face(p, inward, tcp)
    out["tcp"], out["joints"] = np.round(tcp, 4).tolist(), [round(v, 4) for v in q]
    truth = dt._truth(hw)
    if truth is not None:
        out["truth"] = truth
        log.info("the door (sim only, true): %s", truth)
    if not jobs:
        step("square to the door's inner face (--no-jobs: the nut and the module left)")
        return out
    out["jobs"] = module_jobs.run(hw, cell, out.get("knob", {}).get("cabinet"), p, inward,
                                  fast, knob.SLOW * scale, step)  # fmt: skip
    return out


def parser() -> argparse.ArgumentParser:
    ap = kw.parser()
    ap.prog, ap.description = "team_solution.latch_workflow", __doc__
    ap.set_defaults(open_deg=OPEN_DEG)
    ap.add_argument("--back-deg", type=float, default=BACK_DEG,
                    help="after opening, the door back towards this (deg)")  # fmt: skip
    ap.add_argument("--out", type=Path, metavar="FILE",
                    help="save the result (.json), the force by door angle too")  # fmt: skip
    ap.add_argument("--no-feel", action="store_true",
                    help="open to --open-deg, not till the force feels the latch pass")  # fmt: skip
    ap.add_argument("--latch-only", action="store_true",
                    help="the door on the latch already: the marker, the alignment")  # fmt: skip
    ap.add_argument("--no-jobs", action="store_true",
                    help="stop square to the door's face: not the nut and the module")  # fmt: skip
    ap.add_argument("--latch-marker-id", type=int, default=LATCH_ARUCO["id"])
    ap.add_argument("--latch-marker-side", type=float, default=LATCH_ARUCO["side"],
                    help="the latch marker's black square, m")  # fmt: skip
    return ap


def main(argv: list[str] | None = None, show: kw.Show | None = None) -> int:
    args = params.parse(parser, argv, keep=("scale", "bug_fixes"))  # its own open_deg
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LATCH_ARUCO.update(id=args.latch_marker_id, side=args.latch_marker_side)
    if args.marker_pdf:
        logging.info("the latch's marker to print: %s", kw.marker_pdf(args.marker_pdf, LATCH_ARUCO,
                                                                      where=WHERE))  # fmt: skip
        return 0
    hw = HardwareClient(args.url, timeout=120)
    knob.choose_detector(hw, args.detector)
    cell = DoorCell.load(args.cell or CELL_FILE)
    term = dt.Terminal() if sys.stdin.isatty() and args.confirm else None
    aruco = {"dict": args.marker_dict, "id": args.marker_id, "side": args.marker_side}
    try:
        open_deg = 103.0 if args.no_feel and args.open_deg == OPEN_DEG else args.open_deg
        out = run(hw, cell, latch_only=args.latch_only, open_deg=open_deg, feel=not args.no_feel,
                  back_deg=args.back_deg, scale=args.scale, jobs=not args.no_jobs,
                  confirm=term.ask if term else None, show=show,
                  poses=kw.load_poses(args.poses), order=args.order,
                  aruco=aruco if args.aruco else None, icp_poses=args.icp_poses,
                  near_look=args.near_look, depth=args.marker_depth,
                  drift=knob.Drift.load(args.drift) if args.drift else None,
                  bug_fixes=args.bug_fixes)  # fmt: skip
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        if show is not None:
            show.step(f"STOPPED: {err}")
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %s", {k: v for k, v in out.items() if k != "latch_samples"})
    if args.out:
        args.out.write_text(json.dumps(out, indent=1, default=str))
        logging.info("saved: %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
