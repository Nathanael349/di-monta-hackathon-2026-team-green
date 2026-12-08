"""
Open the cabinet door, perceived with the wrist D455:

1. **detect**: depth from a far view, the cabinet's CAD fitted to it (ICP); then from close to the
   knob, fitted again around the knob: the correction gets finer as the arm comes closer
2. **push**: push the top of the knob back (it turns about its stem): the latch releases and the
   door pops ajar
3. **detect the door**: its angle about the hinge, from the depth
4. **grip** the door's front with the suction cup (Schmalz ECBPi)
5. **open** it along the arc about the detected hinge until it latches (``latched``) or reaches
   ``MAX_OPEN``; let go, back off, home

    python -m team_solution.door --url http://localhost:8081     the MuJoCo cell (make mujoco)
    python -m team_solution.door --url http://localhost:8080     the robot: YOUR SLOT ONLY
    python -m team_solution.door --dry-run --confirm             detect only, no contact
    python -m team_solution.door --scale 0.1 --confirm           new motions: 10 %, 50 %, 100 %

Press Enter while the door opens to say it has latched. It talks to the hardware server only
through ``HardwareClient`` (move_joints, move_path, gripper, rgbd, state), so the simulation and
the robot get the same commands. ``door_cell.json`` is where the CAD puts the cabinet (``make
door-cell``); perception corrects it. The MuJoCo cell also reports the door's true state in
``state()["door"]``: only ``sim_latched`` and the checks marked *sim only* use it, and on the
robot they are skipped or replaced (``latched``).
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from team_solution import cabinet
from team_solution.geometry import ik, matrix_to_posture, rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

CELL_FILE = Path(__file__).with_name("door_cell.json")
HOME = [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]
SPEED, SLOW = 0.6, 0.15  # rad/s: free moves, moves in contact
MAX_OPEN = 100.0  # deg: the door is opened no further, latched or not
STEP = 2.0  # deg between the swing's waypoints
CHUNK = 2  # waypoints per move while opening: ``latched`` is asked after each (4 deg)
HANDOVER = 76.0  # deg: the cup lets go of the front and grips the inside: past ~85 deg the
# front faces away from the robot and the forearm, reaching round the door's edge, hits it
INNER_SEED = [1.1, -0.8, 1.7, -4.1, 0.75, 4.71]  # wrist 3 on the turn away from its -360 deg limit
GRIP_MARGIN = 1.0  # deg: grip the door planned this much less open than detected. The cup then
# presses the free door back a little rather than stopping short of it (the cell: it grips with
# the door up to 6 deg more open than planned, and misses it 2 deg less open)
RELEASED = 2.0  # deg: the door detected at least this open after the push: the latch released
KNOB_PUSH = 0.006  # m the cup pushes the knob's top back
KNOB_TILT = np.radians(30)  # the cup turned away from the door, which it would hit
KNOB_SEED = [0.77, -0.77, 1.38, -3.75, -0.25, 3.14]  # IK seed: elbow up, camera away from the door
FOLD = [-2.0, 2.8, -0.8, -np.pi / 2, 0.0]  # joints 2-6: the arm within 0.4 m of its axis
# where the camera looks from (base frame, m, from its target): the D455 reads nothing nearer
# than 0.4 m, so the close view is about 0.5 m from the knob
FAR_VIEW = np.array([0.07, 0.95, 0.55])  # from the door's centre: the whole cabinet front
KNOB_VIEW = np.array([-0.25, 0.4, 0.15])  # from the knob
INNER_VIEW = 0.5  # m off the door's inside: the cup waits there while the camera looks
DOOR_CENTRE = cabinet.DOOR_MIDDLE  # door frame: the middle of its front
LIMIT = 2 * np.pi - 0.05  # rad: the joints' limit, less a margin
FRAMES = 3  # depth frames merged per look


class DoorError(RuntimeError):
    pass


@dataclass
class DoorCell:
    """Where the door and the knob are, in the robot's base frame (m), with the door shut."""

    hinge: np.ndarray  # door frame origin, on the hinge axis
    door_rot: np.ndarray  # door frame (3x3): x towards the knob, y up, z out of the front
    hinge_axis: np.ndarray  # in the door frame; + deg opens the door
    knob: np.ndarray  # knob frame origin: where its stem meets the plate
    knob_rot: np.ndarray  # knob frame: x out of the door's side, y up, z out of the front
    grab: np.ndarray  # door frame: where the cup grips, on the front face
    normal: np.ndarray  # door frame: the face normal there, out of the front
    inner_grab: np.ndarray  # door frame: where the cup grips on the inside, for the last part
    inner_normal: np.ndarray  # door frame: out of the inside face
    cup_length: float  # flange -> cup tip along the flange's z

    @classmethod
    def load(cls, path: str | Path = CELL_FILE) -> DoorCell:
        raw = json.loads(Path(path).read_text())
        return cls(**{k: np.asarray(raw[k], float) if k != "cup_length" else float(raw[k])
                      for k in cls.__dataclass_fields__})  # fmt: skip

    def moved(self, t: np.ndarray) -> DoorCell:
        """The cell with the cabinet moved by ``t`` (4x4, base frame): what perception found."""
        r, p = t[:3, :3], t[:3, 3]
        return DoorCell(r @ self.hinge + p, r @ self.door_rot, self.hinge_axis, r @ self.knob + p,
                        r @ self.knob_rot, self.grab, self.normal, self.inner_grab,
                        self.inner_normal, self.cup_length)  # fmt: skip

    def face(self, inner: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Grab point and normal (door frame) on the front, or the inside."""
        return (self.inner_grab, self.inner_normal) if inner else (self.grab, self.normal)

    def door_frame(self, deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Door frame (origin, rotation) with the door open ``deg``."""
        return self.hinge, self.door_rot @ rotvec_to_matrix(self.hinge_axis * np.radians(deg))

    def door_point(self, p_door, deg: float = 0.0) -> np.ndarray:
        origin, rot = self.door_frame(deg)
        return origin + rot @ p_door


# ---------------------------------------------------------------- planning


def _pose(cell: DoorCell, tip, z_axis, x_hint) -> np.ndarray:
    """Flange pose (4x4) that puts the cup's tip at ``tip``, pointing along ``z_axis``."""
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = np.asarray(tip) - cell.cup_length * z
    return t


def _look(eye, target, t_flange_cam) -> np.ndarray:
    """Flange pose (4x4) that puts the camera at ``eye``, looking at ``target``, image upright."""
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross([0.0, 0.0, -1.0], z)
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return t @ np.linalg.inv(t_flange_cam)


def _ik(poses, seed) -> list[list[float]]:
    out = []
    for t in poses:
        q = ik(matrix_to_posture(t), seed)
        if q is None:
            raise DoorError(f"no IK solution for the flange at {np.round(t[:3, 3], 3)}")
        q = np.asarray(seed) + (np.asarray(q) - seed + np.pi) % (2 * np.pi) - np.pi  # nearest turn
        q -= np.sign(q) * 2 * np.pi * (np.abs(q) > LIMIT)  # ... within the joints' +-360 deg
        out.append(seed := [float(v) for v in q])
    return out


def plan_knob(cell: DoorCell) -> list[list[float]]:
    """Joints to approach the knob, touch it, turn it (top pushed back), clear the door."""
    k_pos, k_rot = cell.knob, cell.knob_rot
    # the cup meets the front edge of the plate's upper half and pushes it back, along the door's
    # side (tangentially): the knob turns about its stem
    face = k_pos + k_rot @ [0.005, 0.033, 0.0125]  # high: the lever is the cup's lowest point
    push = -k_rot[:, 2]
    axis = np.cos(KNOB_TILT) * push - np.sin(KNOB_TILT) * k_rot[:, 0]
    side = [1, 0, 0]  # the camera on the far side from the door
    poses = [_pose(cell, face - axis * s, axis, side) for s in (0.10, 0.003)]  # approach, touch
    poses.append(_pose(cell, face + push * KNOB_PUSH, axis, side))
    # clear of the door's edge, which comes forward when the door pops open: out and towards us
    poses.append(_pose(cell, face + k_rot @ [0.15, 0, 0.3], axis, side))
    return _ik(poses, KNOB_SEED)


def _on_door(cell: DoorCell, deg: float, off: float, shift=(0, 0, 0), inner=False) -> np.ndarray:
    """The cup square to the door's face (front or ``inner``) at its grab point, ``off`` (m) off."""
    _, r = cell.door_frame(deg)
    grab, normal = cell.face(inner)
    tip = cell.door_point(grab + normal * off, deg) + shift
    return _pose(cell, tip, -(r @ normal), [0, 0, 1])


def plan_door(cell: DoorCell, start_deg: float, end_deg: float, seed, inner=False) -> dict:
    """Joints to grip the door's front (or ``inner`` face) at ``start_deg`` and swing it about the
    hinge to ``end_deg``, one waypoint per ``STEP``: ``approach`` (2), ``swing``, its ``angles``."""
    angles = [float(a) for a in np.r_[np.arange(start_deg, end_deg, STEP), end_deg]]
    swing = [_on_door(cell, deg, 0.002, inner=inner) for deg in angles]
    off = [_on_door(cell, start_deg, o, inner=inner) for o in (0.25, 0.05)]
    q = _ik([*off, *swing], seed)
    return {"approach": q[:2], "swing": q[2:], "angles": angles}


def plan_leave(cell: DoorCell, deg: float, seed, inner=False) -> list[list[float]]:
    """Off the door at ``deg``: straight back, then away and up."""
    poses = [_on_door(cell, deg, 0.12, inner=inner),
             _on_door(cell, deg, 0.4, (0, 0.2, 0.2), inner=inner)]  # fmt: skip
    return _ik(poses, seed)


# ---------------------------------------------------------------- perception


def look(hw, frames: int = FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Depth from where the camera is, as a cloud in the base frame, and ``T_flange_cam``."""
    clouds, t_fc = [], None
    for _ in range(frames):
        frame = hw.rgbd()
        t_fc = cabinet.flange_cam(frame)
        clouds.append(cabinet.depth_cloud(frame, t_flange_cam=t_fc))
    return cabinet.voxel_down(np.vstack(clouds)), t_fc


def detect_cabinet(hw, cad, cell: DoorCell, t_fc, speed: float, confirm) -> np.ndarray:
    """The cabinet's correction ``t`` (real = ``t`` @ CAD): a far view, then close to the knob."""
    target = cell.door_point(DOOR_CENTRE)
    q_far = _ik([_look(target + FAR_VIEW, target, t_fc)], KNOB_SEED)[0]
    confirm("look at the cabinet")
    _check(hw.move_joints(q_far, speed=speed), "far view")
    cloud, t_fc = look(hw)
    t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell)
    _log_fit("cabinet, far", cell, t, rms, frac)
    knob = cell.moved(t).knob
    q_near = _ik([_look(knob + KNOB_VIEW, knob, t_fc)], q_far)[0]
    confirm("look at the knob, close")
    _check(hw.move_joints(q_near, speed=speed), "knob view")
    cloud, _ = look(hw)
    t2, rms, frac = cabinet.fit_cabinet(cloud, cad, cell, t, near=knob)
    moved = np.linalg.norm(cell.moved(t2).knob - knob) * 1000
    _log_fit(f"cabinet, at the knob (knob moved {moved:.1f} mm)", cell, t2, rms, frac)
    return t2


def detect_door(hw, cad, cell: DoorCell, q_view, speed: float, confirm, lo=0.0, hi=60.0):
    """The door's angle (deg) about the detected hinge, searched in ``lo``-``hi``, seen from
    ``q_view`` (joints)."""
    confirm("look at the door")
    _check(hw.move_joints(q_view, speed=speed), "door view")
    cloud, _ = look(hw)
    deg, frac = cabinet.fit_door_angle(cloud, cad, cell, lo, hi)
    truth = _truth(hw)
    log.info("door: %.1f deg detected (%.0f %% of the points on it)%s", deg, frac * 100,
             f", {truth['deg']:.1f} true (sim only)" if truth else "")  # fmt: skip
    return deg


def _log_fit(what: str, cell: DoorCell, t, rms: float, frac: float) -> None:
    """How far the door's centre is from where the CAD has it, and how much the cabinet turned."""
    centre = cell.door_point(DOOR_CENTRE)
    moved = (t[:3, :3] @ centre + t[:3, 3] - centre) * 1000
    yaw = np.degrees(np.arctan2(t[1, 0], t[0, 0]))
    log.info("%s: door centre %s mm and turned %.2f deg from the CAD; rms %.1f mm, %.0f %% inliers",
             what, np.round(moved, 1), yaw, rms * 1000, frac * 100)  # fmt: skip


# ---------------------------------------------------------------- running


def _check(result: dict, what: str) -> dict:
    if result.get("status") not in ("arrived", "done"):
        raise DoorError(f"{what}: {result.get('status')} {result.get('reason')}")
    log.info("%s: %s", what, result.get("status"))
    return result


def _truth(hw) -> dict | None:
    """Sim only: the door's true state, which the MuJoCo cell reports and the robot doesn't."""
    return hw.state().get("door")


def sim_latched(at_deg: float = MAX_OPEN) -> Callable:
    """Sim only: 'latched' once the door's true angle reaches ``at_deg``. Stands in for the latch's
    sensor; on the robot replace it (or press Enter)."""

    def latched(hw) -> bool:
        door = _truth(hw)
        return door is not None and door["deg"] >= at_deg - 0.5

    return latched


class Terminal:
    """One reader of the terminal for ``ask`` (``--confirm``) and ``latched`` (Enter)."""

    def __init__(self) -> None:
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.lines.put(line.strip())

    def drain(self) -> None:
        while not self.lines.empty():
            self.lines.get_nowait()

    def ask(self, step: str) -> None:
        self.drain()
        print(f"next: {step}. Enter = go, anything else = stop > ", end="", flush=True)
        if self.lines.get():
            raise DoorError(f"stopped before: {step}")

    def latched(self, hw) -> bool:
        try:
            self.lines.get_nowait()
        except queue.Empty:
            return False
        log.info("latched: Enter pressed")
        return True


def open_door(hw, cell: DoorCell, cad=None, dry_run: bool = False, confirm=None,
              scale: float = 1.0, latched=None, before_open=None) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods). ``cell``: the CAD's
    placement, which perception corrects. ``confirm(step)`` is called before each stage and may
    raise to stop. ``dry_run``: detect the cabinet only, no contact. ``scale``: speed factor (new
    motions: 0.1, then 0.5, then 1). ``latched(hw)``: asked while opening; True stops it.
    ``before_open()``: called just before opening (the terminal: forget earlier Enters).
    Returns ``{"cabinet": correction, "pop_deg", "open_deg"}`` (``open_deg``: planned).
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    latched = latched or (lambda hw: False)
    fast, slow = SPEED * scale, SLOW * scale
    cad = cad or cabinet.CabinetCad.load(CELL_FILE)
    out: dict = {}

    # 1. detect the cabinet, finer as the camera comes closer
    confirm("home")
    _check(hw.move_joints(HOME, speed=fast), "home")
    _, t_fc = look(hw, frames=1)
    t = detect_cabinet(hw, cad, cell, t_fc, fast, confirm)
    out["cabinet"] = t.tolist()
    cell = cell.moved(t)
    if dry_run:
        confirm("home")
        _check(hw.move_joints(HOME, speed=fast), "home")
        return out

    # 2. push the knob
    knob = plan_knob(cell)
    confirm("to the knob, push its top back")
    _check(hw.move_joints(knob[0], speed=fast), "knob approach")
    _check(hw.move_path(knob[1:3], speed=slow), "knob turned")
    _check(hw.move_path([knob[1], knob[0], knob[3]], speed=slow), "clear of the door")

    # 3. detect the door
    target = cell.door_point(DOOR_CENTRE)
    q_view = _ik([_look(target + FAR_VIEW, target, t_fc)], KNOB_SEED)[0]
    pop = detect_door(hw, cad, cell, q_view, fast, confirm)
    out["pop_deg"] = pop
    if pop < RELEASED:
        raise DoorError(f"the door is {pop:.1f} deg open: the latch didn't release")

    # 4. grip the front, swing it to HANDOVER
    q = plan_door(cell, max(pop - GRIP_MARGIN, 0.0), HANDOVER, knob[3])
    confirm(f"grip the door's front at {pop:.1f} deg, swing it to {HANDOVER:g} deg")
    _check(hw.move_joints(q["approach"][0], speed=fast), "front: approach")
    _check(hw.move_path([q["approach"][1], q["swing"][0]], speed=slow), "front: on the door")
    _grip(hw, "front")
    deg, done = _swing(hw, q, slow, latched)
    out["open_deg"] = deg
    _check(hw.gripper("open"), "vacuum off")
    _check(hw.move_path(plan_leave(cell, deg, hw.joints()), speed=slow), "off the door")

    # 5. round the door's free edge to its inside (fold in, pan, out), look at it again from
    # there, grip the inside and swing it on until it latches
    if not done:
        q_off = _ik([_on_door(cell, deg, INNER_VIEW, inner=True)], INNER_SEED)[0]
        pan = hw.joints()[0]
        confirm("fold in, round the door's edge to its inside")
        _check(hw.move_path([[pan, *FOLD], [q_off[0], *FOLD]], speed=fast), "folded round")
        deg = detect_door(hw, cad, cell, q_off, fast, confirm, max(deg - 20, 0), deg + 20)
        q = plan_door(cell, min(deg + GRIP_MARGIN, MAX_OPEN), MAX_OPEN, q_off, inner=True)
        confirm(f"grip the door's inside at {deg:.1f} deg, open it until it latches")
        _check(hw.move_path(q["approach"] + q["swing"][:1], speed=slow), "inside: on the door")
        _grip(hw, "inside")
        if before_open:
            before_open()
        deg, _ = _swing(hw, q, slow, latched)
        out["open_deg"] = deg
        _check(hw.gripper("open"), "vacuum off")
        _check(hw.move_path(plan_leave(cell, deg, hw.joints(), True), speed=slow), "off the door")
    pan = hw.joints()[0]
    _check(hw.move_path([[pan, *FOLD], [0.0, *FOLD], HOME], speed=fast), "home")
    truth = _truth(hw)
    if truth:
        log.info("door (sim only, true): %s", truth)
    return out


def _grip(hw, face: str) -> None:
    _check(hw.gripper("close"), "vacuum on")
    truth = _truth(hw)
    if truth is not None and not truth["gripped"]:  # sim only: the ECBPi's signal isn't read
        hw.gripper("open")
        raise DoorError(f"the cup didn't grip the door's {face}")


def _swing(hw, q: dict, speed: float, latched) -> tuple[float, bool]:
    """Along the planned arc, ``CHUNK`` waypoints a move, asking ``latched`` after each. Returns
    the angle reached (planned) and whether it latched."""
    reached = q["angles"][0]
    for i in range(1, len(q["swing"]), CHUNK):
        _check(hw.move_path(q["swing"][i : i + CHUNK], speed=speed), "swinging")
        reached = q["angles"][min(i + CHUNK, len(q["angles"])) - 1]
        truth = _truth(hw)
        log.info("door: %.0f deg planned%s", reached,
                 f", {truth['deg']:.1f} true (sim only)" if truth else "")  # fmt: skip
        if latched and latched(hw):
            log.info("door latched at %.0f deg", reached)
            return reached, True
    if reached >= MAX_OPEN:
        log.info("door at %.0f deg: the most it is opened, no latch signal", reached)
    return reached, False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.door", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's placement (.json)")
    ap.add_argument("--dry-run", action="store_true", help="detect the cabinet only, no contact")
    ap.add_argument("--confirm", action="store_true", help="ask before each stage")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--latch-deg", type=float, default=MAX_OPEN,
                    help="sim only: the door latches at this true angle")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(args.url)
    term = Terminal() if sys.stdin.isatty() else None
    sim = sim_latched(args.latch_deg) if _truth(hw) is not None else None

    def latched(hw) -> bool:  # on the robot: Enter (or your sensor, in place of sim_latched)
        return bool(term and term.latched(hw)) or bool(sim and sim(hw))

    try:
        out = open_door(hw, DoorCell.load(args.cell), None, args.dry_run,
                        term.ask if term and args.confirm else None, args.scale, latched,
                        term.drain if term else None)  # fmt: skip
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %s", {k: v for k, v in out.items() if k != "cabinet"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
