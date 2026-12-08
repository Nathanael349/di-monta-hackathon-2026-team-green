"""
Open the cabinet door:

1. **push the knob**: the cup pushes the knob's top back (it turns about its stem); the latch
   releases and the door pops ajar
2. **the door's angle**: in MuJoCo the simulation's truth; on the robot the camera
   (``--perceive``) or, without it, ``POP_DEG``
3. **grip the door's free edge** with the suction cup (Schmalz ECBPi) and swing it, in one go,
   along the arc about the hinge until it latches (``latched``) or reaches ``MAX_OPEN``
4. let go, back off, fold in, home

    python -m team_solution.door --url http://localhost:8081     the MuJoCo cell (make mujoco)
    python -m team_solution.door --url http://localhost:8080     the robot: YOUR SLOT ONLY
    python -m team_solution.door --scale 0.1 --confirm           new motions: 10 %, 50 %, 100 %
    python -m team_solution.door --perceive --dry-run --confirm  the robot: find the cabinet only

Press Enter while the door opens to say it has latched. It talks to the hardware server only
through ``HardwareClient`` (move_joints, move_path, gripper, state; rgbd with ``--perceive``),
so the simulation and the robot get the same commands.

The motions are a plan: ``plan_push`` and ``plan_open`` give its stages (waypoints, the door's
angle, whether the cup may touch), ``open_door`` runs them, and ``mujoco_cell.door_plan`` checks
the same stages for collisions with the cell and the arm itself (a test keeps 2 cm). Why the
free edge: holding the front, the arm can't follow the door past about 85 deg (the front then
faces away and the forearm, reaching round the door, hits it), and the wrist's camera hits the
forearm from about 50 deg. The edge faces the robot more as the door opens, and the cup lands on
it even if the door's angle is off (the edge is 11 cm deep; 1 deg moves it 1 cm across): in the
cell it opened the door with the angle 6 deg off either way, ending about that far off 100.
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

from team_solution.geometry import ik, matrix_to_posture, rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

CELL_FILE = Path(__file__).with_name("door_cell.json")
HOME = [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]
SPEED, SLOW = 0.6, 0.15  # rad/s: free moves, moves in contact
MAX_OPEN = 100.0  # deg: the door is opened no further, latched or not
POP_DEG = 10.0  # GUESS: how far the door pops, when nothing measures it (robot, no camera)
STEP = 2.0  # deg between the swing's waypoints
CHUNK = 2  # waypoints per move while opening: ``latched`` is asked after each (4 deg)
LIMIT = 2 * np.pi - 0.05  # rad: the joints' limit, less a margin
# the knob: the cup meets the front edge of the plate's upper half, turned away from the door
KNOB_PUSH = 0.0045  # m the cup pushes the knob's top back: it turns ~24 deg (releases at 15)
KNOB_TILT = np.radians(50)  # the cup turned away from the door: the ECBPi (76 mm) clears it
KNOB_SEED = [0.77, -0.77, 1.38, -3.75, -0.25, 3.14]  # IK seed: elbow up, camera away from the door
# the grip on the door's free edge, chosen by mujoco_cell.door_plan's search: the most clearance
GRIP_ROLL = np.radians(270)  # the cup's turn about its axis (0: its x as near up as can be)
GRIP_SEED = [0.85, -0.58, 0.91, -0.34, -0.58, 0.0]  # IK seed at the start of the swing
APPROACH = (0.15, 0.05)  # m off the edge, along its normal, before the cup touches
LEAVE = (0.12, 0.30)  # m off the edge after letting go; the second also 0.25 m up
FOLD = [-2.6, 2.0, -0.7, -np.pi / 2]  # joints 2-5: tucked in, clear of itself and the open door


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
    grab: np.ndarray  # door frame: where the cup grips, on the door's free edge
    normal: np.ndarray  # door frame: the edge's normal there, out of the door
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
                        r @ self.knob_rot, self.grab, self.normal, self.cup_length)  # fmt: skip

    def door_frame(self, deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Door frame (origin, rotation) with the door open ``deg``."""
        return self.hinge, self.door_rot @ rotvec_to_matrix(self.hinge_axis * np.radians(deg))

    def door_point(self, p_door, deg: float = 0.0) -> np.ndarray:
        origin, rot = self.door_frame(deg)
        return origin + rot @ p_door


@dataclass
class Stage:
    """One motion of the plan: ``move_joints`` to ``waypoints[0]`` (``kind`` "joints") or
    ``move_path`` through them ("path"), with the door at ``door[i]`` deg as the arm reaches
    waypoint ``i`` (``door[0]``: at the start). ``contact``: the cup may touch the knob or door."""

    name: str
    kind: str
    waypoints: list[list[float]]
    door: list[float]
    contact: bool = False


# ---------------------------------------------------------------- planning


def _pose(cell: DoorCell, tip, z_axis, x_hint, roll: float = 0.0) -> np.ndarray:
    """Flange pose (4x4) that puts the cup's tip at ``tip``, pointing along ``z_axis``, its x
    towards ``x_hint`` turned ``roll`` (rad) about the cup's axis."""
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    x = rotvec_to_matrix(z * roll) @ (x / np.linalg.norm(x))
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = np.asarray(tip) - cell.cup_length * z
    return t


def _ik(poses, seed) -> list[list[float]]:
    """Joints for each flange pose, each the solution nearest the one before, within limits."""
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


def plan_push(cell: DoorCell, pop_deg: float = POP_DEG) -> list[Stage]:
    """From home: to the knob, push its top back, back off clear of the door as it pops."""
    k = plan_knob(cell)
    return [
        Stage("to the knob", "joints", [k[0]], [0, 0]),
        Stage("push the knob", "path", k[1:3], [0, 0, 0], contact=True),
        Stage("clear of the door", "path", [k[1], k[0], k[3]], [0, 0, pop_deg, pop_deg], True),
    ]


def _on_edge(cell: DoorCell, deg: float, off: float, up: float = 0.0) -> np.ndarray:
    """The cup square to the door's free edge at the grab point, ``off`` (m) out of it."""
    _, r = cell.door_frame(deg)
    tip = cell.door_point(cell.grab + cell.normal * off, deg) + [0, 0, up]
    return _pose(cell, tip, -(r @ cell.normal), [0, 0, 1], GRIP_ROLL)


def plan_open(cell: DoorCell, start_deg: float, seed=None, end_deg: float = MAX_OPEN):
    """From clear of the knob: onto the door's edge with the door at ``start_deg``, and the swing
    to ``end_deg``, one waypoint per ``STEP`` (the swing's stage has its ``angles``)."""
    angles = [float(a) for a in np.r_[np.arange(start_deg, end_deg, STEP), end_deg]]
    poses = [_on_edge(cell, start_deg, off) for off in APPROACH]
    q = _ik(poses + [_on_edge(cell, a, 0.0) for a in angles], seed or GRIP_SEED)
    s = start_deg
    return [
        Stage("to the door's edge", "joints", [q[0]], [s, s]),
        Stage("onto the edge", "path", [q[1], q[2]], [s, s, s], contact=True),
        Stage("swing it open", "path", q[2:], [s, *angles], contact=True),  # q[2]: the grip
    ]


def plan_leave(cell: DoorCell, deg: float, seed) -> list[Stage]:
    """Off the door's edge at ``deg``, fold in, turn, home."""
    q = _ik([_on_edge(cell, deg, LEAVE[0]), _on_edge(cell, deg, LEAVE[1], up=0.25)], seed)
    fold = [[q[-1][0], *FOLD, q[-1][5]], [0.0, *FOLD, 0.0]]
    return [
        Stage("off the door", "path", q, [deg] * 3, contact=True),
        Stage("fold in, home", "path", [*fold, HOME], [deg] * 4),
    ]


# ---------------------------------------------------------------- running


def _check(result: dict, what: str) -> dict:
    if result.get("status") not in ("arrived", "done"):
        raise DoorError(f"{what}: {result.get('status')} {result.get('reason')}")
    log.info("%s: %s", what, result.get("status"))
    return result


def _run(hw, stage: Stage, speed: float) -> None:
    if stage.kind == "joints":
        _check(hw.move_joints(stage.waypoints[0], speed=speed), stage.name)
    else:
        _check(hw.move_path(stage.waypoints, speed=speed), stage.name)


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


def open_door(hw, cell: DoorCell, *, perceive: bool = False, dry_run: bool = False, confirm=None,
              scale: float = 1.0, latched=None, before_open=None) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods), from ``cell`` (the CAD's
    poses). ``perceive``: correct them with the camera first (``team_solution.cabinet``), and
    measure the door's angle with it. ``dry_run``: only that, no contact. ``confirm(step)`` is
    called before each stage and may raise to stop. ``scale``: speed factor (new motions: 0.1,
    then 0.5, then 1). ``latched(hw)``: asked while opening; True stops it. ``before_open()``:
    called just before opening (the terminal: forget earlier Enters).
    Returns ``{"pop_deg", "open_deg"}`` (``open_deg``: planned), with perception ``"cabinet"``.
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    latched = latched or (lambda hw: False)
    fast, slow = SPEED * scale, SLOW * scale
    out: dict = {}
    eyes = None
    confirm("home")
    _check(hw.move_joints(HOME, speed=fast), "home")
    if perceive:
        from team_solution import perceive as eyes

        cell, out["cabinet"] = eyes.find_cabinet(hw, cell, fast, confirm)
    if dry_run:
        confirm("home")
        _check(hw.move_joints(HOME, speed=fast), "home")
        return out

    # 1. push the knob
    for stage in plan_push(cell):
        confirm(stage.name)
        _run(hw, stage, fast if stage.kind == "joints" else slow)

    # 2. how far the door popped
    truth = _truth(hw)
    if eyes is not None:
        pop = eyes.door_angle(hw, cell, fast, confirm)
    elif truth is not None:
        pop = truth["deg"]
        log.info("door: %.1f deg (sim only: the truth)", pop)
    else:
        pop = POP_DEG
        log.info("door: assumed %.0f deg open (not measured)", pop)
    out["pop_deg"] = pop
    if truth is not None and truth["locked"]:
        raise DoorError("the latch didn't release (sim only: the truth)")

    # 3. grip the edge and swing it open until it latches
    to_edge, onto, swing = plan_open(cell, pop)
    confirm(f"grip the door's edge at {pop:.1f} deg")
    _run(hw, to_edge, fast)
    _run(hw, onto, slow)
    _check(hw.gripper("close"), "vacuum on")
    truth = _truth(hw)
    if truth is not None and not truth["gripped"]:  # sim only: the ECBPi's signal isn't read
        hw.gripper("open")
        raise DoorError("the cup didn't grip the door")
    confirm(f"open the door until it latches, at most {MAX_OPEN:g} deg (Enter = latched)")
    if before_open:
        before_open()
    out["open_deg"] = deg = _swing(hw, swing, slow, latched)

    # 4. let go, home
    _check(hw.gripper("open"), "vacuum off")
    for stage in plan_leave(cell, deg, hw.joints()):
        confirm(stage.name)
        _run(hw, stage, slow if stage.contact else fast)
    truth = _truth(hw)
    if truth:
        log.info("door (sim only, true): %s", truth)
    return out


def _swing(hw, swing: Stage, speed: float, latched) -> float:
    """Along the arc, ``CHUNK`` waypoints a move, asking ``latched`` after each. Returns the angle
    reached (planned)."""
    angles = swing.door[1:]  # at each waypoint
    reached = angles[0]
    for i in range(1, len(swing.waypoints), CHUNK):
        _check(hw.move_path(swing.waypoints[i : i + CHUNK], speed=speed), "swinging")
        reached = angles[min(i + CHUNK, len(angles)) - 1]
        truth = _truth(hw)
        log.info("door: %.0f deg planned%s", reached,
                 f", {truth['deg']:.1f} true (sim only)" if truth else "")  # fmt: skip
        if latched(hw):
            log.info("door latched at %.0f deg", reached)
            return reached
    log.info("door at %.0f deg: the most it is opened, no latch signal", reached)
    return reached


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.door", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's poses (.json)")
    ap.add_argument("--perceive", action="store_true", help="correct them with the camera")
    ap.add_argument("--dry-run", action="store_true", help="with --perceive: find it only")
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
        out = open_door(hw, DoorCell.load(args.cell), perceive=args.perceive,
                        dry_run=args.dry_run, confirm=term.ask if term and args.confirm else None,
                        scale=args.scale, latched=latched,
                        before_open=term.drain if term else None)  # fmt: skip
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
