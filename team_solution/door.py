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
the same stages for collisions with the cell and the arm itself (a test keeps 1.5 cm), for the
CAD's cabinet and for cabinets moved and tilted from it within ``CHECKED``. A cabinet found
elsewhere (``--perceive``) gets the plan solved again, each waypoint pinned to its twin in the
checked plan; further than ``CHECKED``, or an arm shape that changes, stops the task before the
arm moves. Why the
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
from typing import Protocol

import numpy as np

from team_solution.geometry import ik, matrix_to_posture, matrix_to_rotvec, rotvec_to_matrix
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
KNOB_PUSH = 0.007  # m the cup pushes the knob's top back: it turns ~22 deg (releases at 15)
KNOB_TILT = np.radians(50)  # the cup turned away from the door: the ECBPi (76 mm) clears it
# ... and down: a level cup square to the arm's plane is the wrist's singularity (joint 5 at 0),
# where joints 4 and 6 turn freely: a 4 deg lean spun them 1.9 rad. Pitched, joint 5 is at -0.26
KNOB_PITCH = np.radians(15)
KNOB_SEED = [0.77, -0.77, 1.38, -3.75, -0.25, 3.14]  # IK seed: elbow up, camera away from the door
# the grip on the door's free edge, chosen by mujoco_cell.door_plan's search: the most clearance
GRIP_ROLL = np.radians(270)  # the cup's turn about its axis (0: its x as near up as can be)
GRIP_SEED = [0.85, -0.58, 0.91, -0.34, -0.58, 0.0]  # IK seed at the start of the swing
# m (out of the edge, in front of the door) before the cup touches: in on a diagonal. Straight
# out of a nearly shut door's edge is beside the cabinet, out of reach if it stands 5 cm further
APPROACH = ((0.10, 0.10), (0.03, 0.03))
# m (out, up, front) off the edge after letting go: out on the same diagonal, then up and further
# out. Straight out reached beside the cabinet at small angles, and folded the elbow onto the wrist
# at about 86 deg (the edge then faces the robot) with the cabinet 5 cm nearer
LEAVE = ((0.05, 0.0, 0.05), (0.10, 0.20, 0.10))
FOLD = [-2.6, 2.0, -0.7, -np.pi / 2]  # joints 2-5: tucked in, clear of itself and the open door
DOOR_FOOT = np.array([0.3025, 0.0, 0.1147])  # door frame: on the floor under its front centre
IK_ITERATIONS = 2000  # the knob is near the arm's reach, where IK converges slowly
# A cabinet away from the CAD: the plan is solved again, each waypoint pinned to its twin in the
# checked plan (same arm shape, moved a little). mujoco_cell.door_plan checked that over a range
# of cabinet poses; outside it, or a waypoint further than MAX_SHIFT from its twin, the task stops
MAX_SHIFT = np.pi / 2  # rad, any joint: further is a different shape, even if the signs agree
PIN_STEPS = 8  # the cabinet moved from the CAD's pose to where it was found in this many steps
CHECKED = {  # (min, max): the cabinet poses mujoco_cell.door_plan --range checked; cabinet_shift
    "dx_m": (-0.05, 0.05), "dy_m": (-0.05, 0.05), "turn_deg": (-3.0, 3.0),
    "lean_away_deg": (-4.0, 4.0), "lean_x_deg": (-4.0, 4.0),
    "up_m": (-0.01, 0.01),  # not in the study: it stands on the floor, this is the fit's noise
}  # fmt: skip
POP_RANGE = (3.0, 14.0)  # deg: the door's angle at the grip, as checked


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
    waypoint ``i`` (``door[0]``: at the start). ``contact``: the cup may touch the knob or door.
    ``free``: only where it ends matters, so a motion planner may choose the way (``Planner``)."""

    name: str
    kind: str
    waypoints: list[list[float]]
    door: list[float]
    contact: bool = False
    free: bool = False


class Planner(Protocol):
    """
    Plans the free moves (``Stage.free``, and home) around the cell; the contact moves stay the
    checked waypoints. ``team_green_ros.moveit_planner.MoveItPlanner`` (MoveIt, in the ROS
    container) is one. Without a planner the free moves are the checked joint moves.
    """

    def place(self, cell: DoorCell, cabinet: np.ndarray | None) -> None:
        """The cabinet (``cell``: the CAD's) moved by ``cabinet`` (4x4; None: the CAD's)."""

    def plan(self, start, goal, door_deg: float, speed: float):
        """``(times, positions)`` from joints ``start`` to ``goal`` with the door open
        ``door_deg``, at most ``speed`` rad/s, for ``hw.run_trajectory``."""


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


def _ik(poses, seed, what: str = "") -> list[list[float]]:
    """Joints for each flange pose, each the solution nearest the one before, from ``seed``."""
    out = []
    for t in poses:
        out.append(seed := _solve(t, seed, what))
    return out


def _solve(t, near, what: str = "") -> list[float]:
    """Joints for flange pose ``t``: the solution nearest ``near``, within the joints' limits."""
    q = None
    # at the wrist's singularity (joint 5 at 0) IK converges slowly, if at all: start it off to
    # either side, with more iterations
    goal = matrix_to_posture(t)
    for nudge, n in ((0.0, 1), (0.3, 2), (-0.3, 2), (0.6, 3), (-0.6, 3)):
        q = ik(goal, np.add(near, [0, 0, 0, 0, nudge, 0]), iterations=n * IK_ITERATIONS)
        if q is not None:
            break
    if q is None:
        raise DoorError(f"{what}: no IK solution for the flange at {np.round(t[:3, 3], 3)}")
    near = np.asarray(near, float)
    q = near + (np.asarray(q) - near + np.pi) % (2 * np.pi) - np.pi  # nearest turn
    q -= np.sign(q) * 2 * np.pi * (np.abs(q) > LIMIT)  # ... within the joints' +-360 deg
    return [float(v) for v in q]


def _part(t: np.ndarray, s: float) -> np.ndarray:
    """``s`` (0-1) of the way from no move to the move ``t`` (4x4)."""
    out = np.eye(4)
    out[:3, :3] = rotvec_to_matrix(matrix_to_rotvec(t[:3, :3]) * s)
    out[:3, 3] = t[:3, 3] * s
    return out


def _pinned(poses_of, ref: DoorCell, cabinet, seed, what: str) -> list[list[float]]:
    """
    Joints for ``poses_of(cell)`` with the cabinet at ``cabinet`` (4x4; None: the CAD's), as the
    same arm shapes as the checked plan (``poses_of(ref)`` from ``seed``): the cabinet moved
    from the CAD's pose to ``cabinet`` in ``PIN_STEPS``, each waypoint solved from where it was
    the step before. A waypoint that can't follow, or comes out as another shape (elbow or
    wrist flipped) or further than ``MAX_SHIFT`` from its twin, stops the task: ``DoorError``.
    """
    pins = _ik(poses_of(ref), seed, what)
    if cabinet is None:
        return pins
    q = pins
    for s in np.linspace(0, 1, PIN_STEPS + 1)[1:]:
        poses = poses_of(ref.moved(_part(cabinet, s)))
        q = [_solve(t, near, what) for t, near in zip(poses, q, strict=True)]
    for i, (a, b) in enumerate(zip(q, pins, strict=True)):
        # the elbow's side by joint 3's sign; the wrist's by joints 4 and 6 (a flip turns both by
        # half a turn). Not by joint 5's sign: the swing takes it through 0, where it is the same
        # shape on either side
        shift = np.abs(np.subtract(a, b)).max()
        if np.sign(a[2]) != np.sign(b[2]) or shift > MAX_SHIFT:
            raise DoorError(f"{what}: waypoint {i} is another arm shape than the checked plan's "
                            f"({shift:.2f} rad off): not checked for collisions")  # fmt: skip
    return q


def _knob_poses(cell: DoorCell) -> list[np.ndarray]:
    """Flange poses: approach the knob, touch it, turn it (top pushed back), clear the door."""
    k_pos, k_rot = cell.knob, cell.knob_rot
    # the cup meets the front edge of the plate's upper half and pushes it back, along the door's
    # side (tangentially): the knob turns about its stem
    face = k_pos + k_rot @ [0.005, 0.033, 0.0125]  # high: the lever is the cup's lowest point
    push = -k_rot[:, 2]
    axis = np.cos(KNOB_TILT) * push - np.sin(KNOB_TILT) * k_rot[:, 0]
    axis = np.cos(KNOB_PITCH) * axis + np.sin(KNOB_PITCH) * np.array([0, 0, -1.0])
    side = [1, 0, 0]  # the camera on the far side from the door
    poses = [_pose(cell, face - axis * s, axis, side) for s in (0.10, 0.003)]  # approach, touch
    poses.append(_pose(cell, face + push * KNOB_PUSH, axis, side))
    # clear of the door's edge, which comes forward when the door pops open: out and towards us
    poses.append(_pose(cell, face + k_rot @ [0.15, 0, 0.3], axis, side))
    return poses


def plan_knob(ref: DoorCell, cabinet=None) -> list[list[float]]:
    """Joints for ``_knob_poses``, the cabinet at ``cabinet`` (None: the CAD's ``ref``)."""
    return _pinned(_knob_poses, ref, cabinet, KNOB_SEED, "the knob")


def plan_push(ref: DoorCell, pop_deg: float = POP_DEG, cabinet=None) -> list[Stage]:
    """From home: to the knob, push its top back, back off clear of the door as it pops."""
    k = plan_knob(ref, cabinet)
    return [
        Stage("to the knob", "joints", [k[0]], [0, 0], free=True),
        Stage("push the knob", "path", k[1:3], [0, 0, 0], contact=True),
        Stage("clear of the door", "path", [k[1], k[0], k[3]], [0, 0, pop_deg, pop_deg], True),
    ]


def _on_edge(cell: DoorCell, deg: float, off: float, up: float = 0.0,
             front: float = 0.0) -> np.ndarray:  # fmt: skip
    """
    The cup on the door's free edge at the grab point, ``off`` (m) out of it (``up``, and
    ``front`` of the door: towards the robot), its axis the edge's
    normal made horizontal. Square to the edge on an upright cabinet; on a leaning one up to the
    lean off square. Why: the swing turns the cup's axis through the wrist's singularity (joint 5
    at 0, about 48 deg into the swing). A horizontal axis goes straight through it with the wrist
    still; one tilted by the lean passes beside it, and the wrist must then turn half over
    within a few degrees of the swing (the cup left the arc by 36 mm at a 2 deg lean).
    """
    _, r = cell.door_frame(deg)
    out = r @ cell.normal
    out = np.array([out[0], out[1], 0.0]) / np.hypot(out[0], out[1])
    ahead = np.array([r[0, 2], r[1, 2], 0.0]) / np.hypot(r[0, 2], r[1, 2])  # the door's front
    tip = cell.door_point(cell.grab, deg) + out * off + ahead * front + [0, 0, up]
    return _pose(cell, tip, -out, [0, 0, 1], GRIP_ROLL)


def _open_poses(cell: DoorCell, start_deg: float, end_deg: float):
    angles = [float(a) for a in np.r_[np.arange(start_deg, end_deg, STEP), end_deg]]
    approach = [_on_edge(cell, start_deg, off, front=front) for off, front in APPROACH]
    return angles, approach + [_on_edge(cell, a, 0.0) for a in angles]


def _leave_poses(cell: DoorCell, deg: float) -> list[np.ndarray]:
    """Off the door's edge at ``deg``: ``LEAVE``."""
    return [_on_edge(cell, deg, out, up, front) for out, up, front in LEAVE]


def stops(n: int) -> list[int]:
    """The swing's waypoints (of ``n``) where ``_swing`` asks ``latched``: where it can stop."""
    return [min(i + CHUNK, n) - 1 for i in range(1, n, CHUNK)]


def plan_open(ref: DoorCell, start_deg: float, end_deg: float = MAX_OPEN, cabinet=None,
              seed=None) -> tuple[list[Stage], dict]:  # fmt: skip
    """
    From clear of the knob: onto the door's edge with the door at ``start_deg`` and the swing to
    ``end_deg``, one waypoint per ``STEP`` (three stages); and, for every angle the swing can stop
    at (it latched), the way off the door and home (``{angle: two stages}``). All solved before
    the cup grips; the cabinet at ``cabinet`` (None: the CAD's ``ref``), pinned to the CAD's plan.
    """
    seed = seed or GRIP_SEED
    angles = _open_poses(ref, start_deg, end_deg)[0]
    q = _pinned(lambda c: _open_poses(c, start_deg, end_deg)[1], ref, cabinet, seed,
                "the door's edge")  # fmt: skip
    s = start_deg
    stages = [
        Stage("to the door's edge", "joints", [q[0]], [s, s], free=True),
        Stage("onto the edge", "path", [q[1], q[2]], [s, s, s], contact=True),
        Stage("swing it open", "path", q[2:], [s, *angles], contact=True),  # q[2]: the grip
    ]
    leaves = {}
    for i in stops(len(angles)):
        a = angles[i]
        lq = _pinned(lambda c, a=a: _leave_poses(c, a), ref, cabinet, q[2 + i],
                     f"off the door at {a:.0f} deg")  # fmt: skip
        fold = [[lq[-1][0], *FOLD, lq[-1][5]], [0.0, *FOLD, 0.0]]
        leaves[a] = [
            Stage("off the door", "path", lq, [a] * 3, contact=True),
            Stage("fold in, home", "path", [*fold, HOME], [a] * 4, free=True),
        ]
    return stages, leaves


def cabinet_shift(cell: DoorCell, t: np.ndarray) -> dict:
    """
    How ``t`` (4x4, base frame) moves the cabinet from where ``cell`` has it, as
    ``mujoco_cell.world.cabinet_offset`` makes one: turned about the vertical, then leaning its top
    away from the robot (-y) and towards +x (deg), about the floor under its door's front centre;
    that point moved (m).
    """
    foot = cell.door_point(DOOR_FOOT)
    r = t[:3, :3]
    moved = r @ foot + t[:3, 3] - foot
    return {
        "dx_m": float(moved[0]),
        "dy_m": float(moved[1]),
        "up_m": float(moved[2]),
        "turn_deg": float(np.degrees(np.arctan2(-r[0, 1], r[1, 1]))),
        "lean_away_deg": float(np.degrees(np.arcsin(np.clip(r[2, 1], -1, 1)))),
        "lean_x_deg": float(np.degrees(np.arctan2(-r[2, 0], r[2, 2]))),
    }


def cabinet_offset(cell: DoorCell, dx: float = 0.0, dy: float = 0.0, yaw_deg: float = 0.0,
                   lean_away_deg: float = 0.0, lean_x_deg: float = 0.0) -> np.ndarray:  # fmt: skip
    """4x4: the inverse of ``cabinet_shift``, as ``mujoco_cell.world.cabinet_offset`` (no MuJoCo
    needed: the ROS container runs it)."""
    rx, ry, rz = np.radians([lean_away_deg, lean_x_deg, yaw_deg])
    turn = rotvec_to_matrix(np.array([0.0, 0.0, rz]))
    away = rotvec_to_matrix(np.array([rx, 0.0, 0.0]))
    side = rotvec_to_matrix(np.array([0.0, ry, 0.0]))
    foot = cell.door_point(DOOR_FOOT)
    t = np.eye(4)
    t[:3, :3] = turn @ away @ side
    t[:3, 3] = foot + [dx, dy, 0] - t[:3, :3] @ foot
    return t


def check_range(cell: DoorCell, t: np.ndarray) -> dict:
    """``cabinet_shift``, if within ``CHECKED`` (where the plan was checked); else ``DoorError``."""
    shift = cabinet_shift(cell, t)
    out = [f"{k} {v:+.3g} not in {CHECKED[k]}" for k, v in shift.items()
           if not CHECKED[k][0] - 1e-6 <= v <= CHECKED[k][1] + 1e-6]  # fmt: skip
    if out:
        raise DoorError(f"the cabinet is further from the CAD than the plan was checked for: "
                        f"{', '.join(out)}")  # fmt: skip
    return shift


# ---------------------------------------------------------------- running


def _check(result: dict, what: str) -> dict:
    if result.get("status") not in ("arrived", "done"):
        raise DoorError(f"{what}: {result.get('status')} {result.get('reason')}")
    log.info("%s: %s", what, result.get("status"))
    return result


def _go(hw, planner: Planner | None, goal, door_deg: float, speed: float, what: str) -> None:
    """To joints ``goal``: planned around the cell by ``planner``, else a joint move."""
    if planner is None:
        _check(hw.move_joints(list(goal), speed=speed), what)
        return
    start = hw.joints()
    if np.abs(np.subtract(start, goal)).max() < 1e-3:
        log.info("%s: already there", what)
        return
    times, positions = planner.plan(start, list(goal), door_deg, speed)
    log.info("%s: planned, %d points, %.1f s", what, len(times), times[-1])
    _check(hw.run_trajectory(times, positions), what)


def _run(hw, stage: Stage, speed: float, planner: Planner | None = None) -> None:
    if planner is not None and stage.free:
        _go(hw, planner, stage.waypoints[-1], stage.door[-1], speed, stage.name)
    elif stage.kind == "joints":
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

    def wait(self, prompt: str) -> None:
        """Until Enter."""
        self.drain()
        print(prompt, end="", flush=True)
        self.lines.get()

    def latched(self, hw) -> bool:
        try:
            self.lines.get_nowait()
        except queue.Empty:
            return False
        log.info("latched: Enter pressed")
        return True


def open_door(hw, cell: DoorCell, *, perceive: bool = False, cabinet=None, dry_run: bool = False,
              confirm=None, scale: float = 1.0, latched=None, before_open=None,
              planner: Planner | None = None, viz=None) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods), from ``cell`` (the CAD's
    poses: the checked plan). Where the cabinet really is, if not there: ``perceive`` (the
    camera, on the robot; it also measures the door's angle) or ``cabinet`` (4x4, base frame,
    real = ``cabinet`` @ CAD; tests). It must be within ``CHECKED``; the plan is then pinned to
    the checked one. ``dry_run``: only find the cabinet, no contact. ``confirm(step)`` is called
    before each stage and may raise to stop. ``scale``: speed factor (new motions: 0.1, then 0.5,
    then 1). ``latched(hw)``: asked while opening; True stops it. ``before_open()``: called just
    before opening (the terminal: forget earlier Enters). ``planner``: plans the free moves
    (home, to the knob, to the door's edge, home again) around the cell, e.g. MoveIt; the
    contact moves are the checked waypoints either way. ``viz``: a ``team_solution.viz.Viz``
    (the 3D view); it follows the arm from here on (``viz.stop()`` ends that).
    Returns ``{"pop_deg", "open_deg"}`` (``open_deg``: planned), and the ``"cabinet"`` shift.
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    latched = latched or (lambda hw: False)
    fast, slow = SPEED * scale, SLOW * scale
    out: dict = {}
    eyes, ref = None, cell
    truth = _truth(hw)
    shut = truth["deg"] if truth else 0.0  # sim only: the truth; on the robot: shut, as found
    if viz is None:
        from team_solution.viz import Viz

        viz = Viz()
    if viz.cell is None:
        viz.setup(ref)
    viz.follow(hw)
    if planner is not None:
        planner.place(ref, None if cabinet is None else np.asarray(cabinet, float))
    confirm("home")
    _go(hw, planner, HOME, shut, fast, "home")
    if perceive:
        from team_solution import perceive as eyes

        cabinet = eyes.find_cabinet(hw, ref, fast, confirm)
    if cabinet is not None:
        cabinet = np.asarray(cabinet, float)
        out["cabinet"] = check_range(ref, cabinet)  # stops if further than checked
        log.info("cabinet from the CAD: %s", {k: round(v, 3) for k, v in out["cabinet"].items()})
        cell = ref.moved(cabinet)
        if planner is not None:
            planner.place(ref, cabinet)
    viz.cabinet(cabinet, shut, "perceived" if perceive else "CAD" if cabinet is None else "given")
    if dry_run:
        confirm("home")
        _go(hw, planner, HOME, shut, fast, "home")
        return out

    # 1. push the knob, if the door can then be opened: don't unlatch a door out of reach
    plan_open(ref, POP_DEG, cabinet=cabinet)
    push = plan_push(ref, cabinet=cabinet)
    viz.stages(push)
    for stage in push:
        confirm(stage.name)
        _run(hw, stage, fast if stage.kind == "joints" else slow, planner)

    # 2. where the door is now, just before the grip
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
    if not POP_RANGE[0] <= pop <= POP_RANGE[1]:
        raise DoorError(f"the door is {pop:.1f} deg open: the plan was checked for "
                        f"{POP_RANGE[0]:g}-{POP_RANGE[1]:g} deg")  # fmt: skip

    # 3. grip the edge and swing it open until it latches: all of it, and every way off the
    # door, solved (and pinned) before the cup touches
    (to_edge, onto, swing), leaves = plan_open(ref, pop, cabinet=cabinet)
    viz.cabinet(cabinet, pop, "popped")
    viz.stages([to_edge, onto, swing], (60, 200, 255))
    confirm(f"grip the door's edge at {pop:.1f} deg")
    _run(hw, to_edge, fast, planner)
    _run(hw, onto, slow)
    _check(hw.gripper("close"), "vacuum on")
    truth = _truth(hw)
    if truth is not None and not truth["gripped"]:  # sim only: the ECBPi's signal isn't read
        hw.gripper("open")
        raise DoorError("the cup didn't grip the door")
    confirm(f"open the door until it latches, at most {MAX_OPEN:g} deg (Enter = latched)")
    if before_open:
        before_open()
    out["open_deg"] = deg = _swing(hw, swing, slow, latched,
                                   lambda d: viz.cabinet(cabinet, d, "opening"))  # fmt: skip
    viz.stages(leaves[deg], (200, 120, 255))

    # 4. let go, home
    _check(hw.gripper("open"), "vacuum off")
    for stage in leaves[deg]:
        confirm(stage.name)
        _run(hw, stage, slow if stage.contact else fast, planner)
    truth = _truth(hw)
    if truth:
        log.info("door (sim only, true): %s", truth)
    return out


def _swing(hw, swing: Stage, speed: float, latched, shown=lambda deg: None) -> float:
    """Along the arc, ``CHUNK`` waypoints a move, asking ``latched`` after each (``shown(deg)``:
    the 3D view). Returns the angle reached (planned)."""
    angles = swing.door[1:]  # at each waypoint
    reached = angles[0]
    for i in range(1, len(swing.waypoints), CHUNK):
        _check(hw.move_path(swing.waypoints[i : i + CHUNK], speed=speed), "swinging")
        reached = angles[min(i + CHUNK, len(angles)) - 1]
        shown(reached)
        truth = _truth(hw)
        log.info("door: %.0f deg planned%s", reached,
                 f", {truth['deg']:.1f} true (sim only)" if truth else "")  # fmt: skip
        if latched(hw):
            log.info("door latched at %.0f deg", reached)
            return reached
    log.info("door at %.0f deg: the most it is opened, no latch signal", reached)
    return reached


def main(argv: list[str] | None = None, planner: Planner | None = None) -> int:
    """The command line; ``planner``: see ``open_door`` (``team_green_ros``'s ``door_task``
    passes MoveIt's)."""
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
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="sim only: where the cabinet is, if the MuJoCo cell was started with "
                         "it moved (its --cabinet); on the robot: --perceive")  # fmt: skip
    ap.add_argument("--viz", metavar="SPEC", help="a live 3D view (Rerun): web[:port], "
                    "save:<file.rrd>, spawn, connect[:url]; see team_solution/viz.py")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from team_solution.viz import Viz, VizLogHandler

    viz = Viz(args.viz, "team_green_door")
    if viz.on:
        logging.getLogger().addHandler(VizLogHandler(viz))
        viz.setup(DoorCell.load(args.cell), args.cell)
    hw = HardwareClient(args.url)
    term = Terminal() if sys.stdin.isatty() else None
    sim = sim_latched(args.latch_deg) if _truth(hw) is not None else None

    def latched(hw) -> bool:  # on the robot: Enter (or your sensor, in place of sim_latched)
        return bool(term and term.latched(hw)) or bool(sim and sim(hw))

    try:
        out = open_door(hw, DoorCell.load(args.cell), perceive=args.perceive,
                        cabinet=cabinet_offset(DoorCell.load(args.cell), *args.cabinet)
                        if args.cabinet else None,
                        dry_run=args.dry_run, confirm=term.ask if term and args.confirm else None,
                        scale=args.scale, latched=latched, planner=planner,
                        before_open=term.drain if term else None, viz=viz)  # fmt: skip
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    else:
        logging.info("done: %s", {k: v for k, v in out.items() if k != "cabinet"})
        return 0
    finally:
        viz.stop()
        viz.hold(term.wait if term else None)


if __name__ == "__main__":
    sys.exit(main())
