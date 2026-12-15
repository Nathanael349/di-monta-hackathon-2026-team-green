"""
module_jobs: after the door is on the latch and its inner face is known from the latch's marker
(``latch_workflow``), the nut and the sensor module, as the team's cell model does them
(``team_green_mujoco_sim/scripts/sim_run.py``, jobs 2 and 3). In the sim only, for now
(``make latch-sim``); the tools' grips and the nut's thread are the sim's ideal rules
(``mujoco_cell.team_parts.TeamTools``).

0. **The door's pose**: the cabinet from ICP (the knob workflow's) gives the hinge; the latch's
   marker gives the inner face's plane: the door's angle is the one whose inner face has that
   normal, and the hinge is moved onto the plane (it lies in it). From the door frame, the stud,
   the nut, the module's hole and its top hinge (``door_module``, taped).
1. **The nut**: the screw remover from its place on the table (``door_module.SR_STAND``), the
   2FG7 closed on its stem from behind; via home to the nut; the socket straight on; held there
   as the tool undoes it (``SR_RATE`` turns/s, ``NUT_TURNS``), following it out 1 mm a turn;
   back out, via home back to its place, let go, back off.
2. **The module**: down into the spare fork's ring on its stand (it clips on), up; via home onto
   the hole's axis, 40 cm out; straight in till the hooks are behind the lip (``HOOK_DEPTH``);
   the module's bottom swung out ``MODULE_REMOVE_SWING`` about its top hinge (the holder lets
   go), lifted 4 cm off it, 25 cm away from the door; via home over the bench
   (``door_module.BENCH``), laid on its back there; the fork up out of its hole, back on its
   stand (it unclips), home.

Moves are joint moves and straight lines, not collision-checked.

    python -m team_solution.latch_workflow --url http://localhost:8082   (it runs this last)
"""

from __future__ import annotations

import logging

import numpy as np

from team_solution import door as dt
from team_solution import door_module as dm
from team_solution import knob
from team_solution.door import HOME, DoorCell, DoorError

log = logging.getLogger(__name__)

SR_APPROACH = 0.15  # m: behind the screw remover's stem before the fingers go round it
LIFT = 0.15  # m: the tool lifted off the table this far
NUT_OUT = 0.20  # m: the socket this far out on the stud's axis before it goes on
SOCKET_PRESS = 0.0015  # m: the socket pressed on past the nut's face (its spring takes it)
FORK_ABOVE = 0.20  # m: the flange above the fork's stand
FORK_OUT = 0.40  # m: the fork out on the hole's axis before it goes in
FORK_IN_SPEED = 0.04  # m/s: the fork in, as the reference (4 cm/s)
SWING_SECONDS = 6.0  # s: the module's bottom swung out
OFF_HINGE, AWAY = 0.04, 0.25  # m: lifted off its hinge, then away from the door
BENCH_ABOVE = 0.20  # m: the module over the bench before it's laid down
ROLLS = (0.0, 180.0, 90.0, 270.0)  # deg: the fork's arms turned about the hole's axis, in order


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _pose(r, p) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def door_pose(cell: DoorCell, cabinet: dict | None, p, inward) -> tuple[np.ndarray, dict]:
    """The door frame now (4x4, base frame): the hinge from ``cabinet`` (the knob workflow's
    ``cabinet_shift`` of ICP; None: the CAD's), its angle from the inner face's normal
    ``inward`` (out of it, to the latch) and its hinge moved onto the face's plane through
    ``p``. And what was found: the angle, how far the plane moved the hinge."""
    c = cell
    if cabinet:
        c = cell.moved(dt.cabinet_offset(cell, cabinet["dx_m"], cabinet["dy_m"],
                                         cabinet.get("turn_deg", 0.0),
                                         cabinet.get("lean_away_deg", 0.0),
                                         cabinet.get("lean_x_deg", 0.0)))  # fmt: skip
    hinge, r0 = c.door_frame(0.0)
    axis = _unit(r0 @ c.hinge_axis)  # + turns open the door (right hand)
    want = -_unit(inward)  # the door's z (out of its front) is against the inner face's normal
    z0 = r0[:, 2]
    a = z0 - axis * (z0 @ axis)
    b = want - axis * (want @ axis)
    deg = float(np.degrees(np.arctan2(axis @ np.cross(a, b), a @ b)))
    origin, r = c.door_frame(deg)
    gap = float((np.asarray(origin) - np.asarray(p)) @ _unit(inward))
    origin = np.asarray(origin) - gap * _unit(inward)
    if cabinet is None:
        log.warning("no cabinet from ICP: the hinge is the CAD's (the face's plane moves it)")
    log.info("the door from the latch's marker: %.1f deg open; the hinge %.1f mm off the face's "
             "plane, moved onto it", deg, 1000 * gap)  # fmt: skip
    return _pose(r, origin), {"door_deg": round(deg, 2), "hinge_to_plane_mm": round(1000 * gap, 1)}


def _at(t: np.ndarray, p) -> np.ndarray:
    return t[:3, :3] @ np.asarray(p, float) + t[:3, 3]


def on_axis(point, axis, side, tip: float, out: float, turn: float = 0.0) -> np.ndarray:
    """Flange pose pointing along -``axis``, its tool tip ``tip`` from the flange at ``point`` +
    ``out`` along the axis, its x along ``side`` turned ``turn`` deg about the axis."""
    a = np.radians(turn)
    side = side * np.cos(a) + np.cross(axis, side) * np.sin(a)
    z = -np.asarray(axis, float)
    return _pose(np.column_stack([side, np.cross(z, side), z]), point + axis * (tip + out))


def swung(d: np.ndarray, pose: np.ndarray, angle: float) -> np.ndarray:
    """``pose`` carried along as the module's bottom swings out ``angle`` deg about its top
    hinge (the door's x through ``door_module.top_hinge``)."""
    pivot = _at(d, dm.top_hinge())
    turn = dm.turn_about(d[:3, 0], np.radians(angle))
    return _pose(turn @ pose[:3, :3], turn @ (pose[:3, 3] - pivot) + pivot)


def above(t: np.ndarray, up: float) -> np.ndarray:
    out = t.copy()
    out[2, 3] += up
    return out


def laid() -> np.ndarray:
    """4x4: the module's frame (the door frame as it hung) laid on its back on the bench: its
    hole's axis up, its top towards +x, its hole's centre over ``BENCH``."""
    a = dm.hole_axis()
    hole = dm.hang(dm.point(dm.TUBE_FROM_HINGE, dm.TUBE_H - dm.HOLE_DOWN))
    u = dm.ours(dm.hang(hole + [0, 0, 1.0]))[0] - dm.ours(hole)[0]  # the module's up, as it hung
    u = _unit(u - a * (u @ a))
    in_module = np.column_stack([a, np.cross(u, a), u])
    in_world = np.column_stack([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0]])
    r = in_world @ in_module.T
    return _pose(r, [dm.BENCH[0], dm.BENCH[1], dm.TABLE_TOP + 0.004] - r @ dm.hole_centre())


class Arm:
    """The moves: joints solved nearest where the arm is (or ``HOME``, ``knob.FAR_SEED``)."""

    def __init__(self, hw, speed: float, slow: float, confirm) -> None:
        self.hw, self.speed, self.slow, self.confirm = hw, speed, slow, confirm

    def solve(self, t, what: str) -> list[float]:
        """The solution nearest the arm's joints, from it, ``HOME`` (also with the base turned
        every 45 deg: the IK finds poses near the base only from a seed facing them) or
        ``knob.FAR_SEED``."""
        now = self.hw.joints()
        pans = [[*np.add(HOME[:1], np.radians(a)), *HOME[1:]] for a in range(45, 360, 45)]
        got = []
        for seed in (now, HOME, knob.FAR_SEED, *pans):
            try:
                got.append(dt._solve(t, seed, what))
            except DoorError:
                continue
            if seed is now or seed is HOME:  # near where the arm is: good enough
                break
        if not got:
            raise DoorError(f"{what}: out of reach")
        return min(got, key=lambda q: np.abs(np.subtract(q, now)).max())

    def joints(self, q, what: str) -> None:
        self.confirm(what)
        knob._path(self.hw, [q], self.speed, what)

    def to(self, t, what: str) -> None:
        self.joints(self.solve(t, what), what)

    def home(self, what: str = "home") -> None:
        self.joints(HOME, what)

    def line(self, a, b, what: str, slow: bool = True) -> None:
        """Straight from ``a`` (where the flange is) to ``b``."""
        self.confirm(what)
        way = knob._chain(knob.line(a, b), self.hw.joints(), what)
        knob._path(self.hw, way, self.slow if slow else self.speed, what)

    def timed(self, poses, seconds: float, what: str) -> None:
        """Through ``poses`` (from where the flange is) evenly in ``seconds``: one motion."""
        self.confirm(what)
        way = knob._chain(poses, self.hw.joints(), what)
        times = np.linspace(0.0, seconds, len(way) + 1).tolist()
        dt._check(self.hw.run_trajectory(times, [self.hw.joints(), *way]), what)

    def flange(self) -> np.ndarray:
        return knob._flange(self.hw)


def _holding(hw, what: str) -> list | None:
    """Sim only: what the cell says the tool holds (None on the robot)."""
    truth = dt._truth(hw)
    tools = (truth or {}).get("tools")
    if tools is None:
        return None
    if what not in tools["holding"]:
        raise DoorError(f"the {what.replace('_', ' ')} isn't held (sim: {tools})")
    return tools["holding"]


def nut(hw, arm: Arm, d: np.ndarray) -> dict:
    """Job 1: the nut off with the screw remover (the module's doc)."""
    stand = dm.sr_stand()
    rs = stand[:3, :3]
    r = np.column_stack([rs[:, 0], np.cross(-rs[:, 1], rs[:, 0]), -rs[:, 1]])  # z: forwards

    def take(back: float, up: float = 0.0) -> np.ndarray:
        """The fingertips round the stem from behind, ``back`` m further back, ``up`` higher."""
        return _pose(r, _at(stand, dm.sr_grip()) + rs[:, 1] * (knob.TIPS + back) + [0, 0, up])

    grasp = take(0.0)
    t_ft = np.linalg.inv(grasp) @ stand  # the tool on the flange, as gripped
    out_axis = -d[:3, 2]  # out of the inner face, along the stud
    seat = _at(d, dm.nut_inner())

    def at_nut(out: float) -> np.ndarray:
        """The flange with the socket's tip ``out`` m out on the stud from the nut's seat."""
        z = np.array([0.0, 0.0, 1.0])
        rt = np.column_stack([np.cross(out_axis, z), out_axis, z])  # its front faces the door
        tool = _pose(rt, seat + out_axis * out - rt @ dm.sr_socket())
        return tool @ np.linalg.inv(t_ft)

    truth = (dt._truth(hw) or {}).get("tools")
    log.info("the nut's seat: %s mm%s", np.round(1000 * seat, 1), "" if truth is None else
             f" (sim, true: {np.round(1000 * np.array(truth['nut_seat']), 1)})")  # fmt: skip
    dt._check(hw.gripper("open"), "gripper open")
    arm.home()
    arm.to(take(SR_APPROACH), "behind the screw remover")
    arm.line(take(SR_APPROACH), grasp, "fingers round its stem, from behind")
    dt._check(hw.gripper("close"), "grip the screw remover")
    _holding(hw, "screw_remover")
    arm.line(grasp, take(0.0, LIFT), "lift it")
    arm.home("home, with the screw remover")
    arm.to(at_nut(NUT_OUT), f"the socket {100 * NUT_OUT:.0f} cm out on the stud")
    arm.line(at_nut(NUT_OUT), at_nut(-SOCKET_PRESS), "the socket onto the nut, pressed on")
    travel = dm.NUT_TURNS * dm.NUT_PITCH
    seconds = dm.NUT_TURNS / dm.SR_RATE
    poses = [at_nut(s) for s in np.linspace(-SOCKET_PRESS, travel, 9)[1:]]
    # a little slower than the nut comes out: it waits for the socket (pressed on, it can't pass)
    arm.timed(poses, seconds * 1.25, f"unscrewing: {dm.NUT_TURNS} turns, following it out")
    knob._still(hw, 0.5)
    truth = (dt._truth(hw) or {}).get("tools")
    if truth is not None and not truth["nut_off"]:
        raise DoorError(f"the nut isn't off (sim: {truth})")
    arm.line(at_nut(travel), at_nut(NUT_OUT), "back out, the nut in the socket")
    arm.home("home, with the screw remover")
    arm.to(above(stand, LIFT) @ np.linalg.inv(t_ft), "over its place on the table")
    arm.line(above(stand, LIFT) @ np.linalg.inv(t_ft), above(stand, 0.002) @ np.linalg.inv(t_ft),
             "put it down")  # fmt: skip
    dt._check(hw.gripper("open"), "let go of it")
    left = arm.flange()
    back = left.copy()
    back[:3, 3] -= left[:3, 2] * SR_APPROACH
    arm.line(left, back, "back off its stem")
    arm.home()
    return {"seat": np.round(seat, 4).tolist(), "turns": dm.NUT_TURNS,
            "truth": truth}  # fmt: skip


def module(hw, arm: Arm, d: np.ndarray) -> dict:
    """Job 2: the module off with the fork, laid on the bench (the module's doc)."""
    stand = dm.fork_stand()
    arm.to(above(stand, FORK_ABOVE), "over the fork")
    arm.line(above(stand, FORK_ABOVE), stand, "down into the fork's ring")
    knob._still(hw, 0.5)
    _holding(hw, "spare_fork")
    arm.line(stand, above(stand, FORK_ABOVE), "lift the fork")
    arm.home("home, with the fork")

    hole, axis = _at(d, dm.hole_centre()), d[:3, :3] @ dm.hole_axis()
    side = _unit(d[:3, 0] - axis * (d[:3, 0] @ axis))
    tip = dm.HOOK_DEPTH + dm.FORK_BACK + dm.FORK_HOOK
    for roll in ROLLS:  # the first whose whole way (in, the swing) is in reach
        try:
            start, hooked = (on_axis(hole, axis, side, tip, out, roll) for out in (FORK_OUT, 0.0))
            arcs = [swung(d, hooked, a) for a in np.linspace(0.0, dm.MODULE_REMOVE_SWING, 46)[1:]]
            q0 = arm.solve(start, "the fork onto the hole's axis")
            knob._chain([*knob.line(start, hooked, 0.02), *arcs], q0, "the fork in, the swing")
            break
        except DoorError as err:
            log.info("the fork's arms at %.0f deg: %s", roll, err)
    else:
        raise DoorError("the fork into the module's hole: out of reach")
    arm.to(start, f"the fork on the hole's axis, {100 * FORK_OUT:.0f} cm out ({roll:.0f} deg)")
    arm.timed(knob.line(start, hooked), FORK_OUT / FORK_IN_SPEED, "the fork into the hole")
    knob._still(hw, 0.5)
    _holding(hw, "module")
    t_fm = np.linalg.inv(hooked) @ d  # the module (its frame the door's as it hung) on the flange
    arm.timed(arcs, SWING_SECONDS, f"swing its bottom out {dm.MODULE_REMOVE_SWING} deg")
    off = above(arcs[-1], OFF_HINGE)
    arm.line(arcs[-1], off, "lift it off the hinge")
    away = off.copy()
    away[:3, 3] += -d[:3, 2] * AWAY
    arm.line(off, away, "away from the door")
    truth = (dt._truth(hw) or {}).get("tools")
    if truth is not None and truth["holder_on"]:
        raise DoorError(f"the module's holder didn't let go (sim: {truth})")
    arm.home("home, with the module")
    bench = laid() @ np.linalg.inv(t_fm)
    arm.to(above(bench, BENCH_ABOVE), "over the bench")
    arm.line(above(bench, BENCH_ABOVE), bench, "lay it on the bench")
    knob._still(hw, 0.5)
    truth = (dt._truth(hw) or {}).get("tools")
    if truth is not None and "module" in truth["holding"]:
        raise DoorError(f"the module didn't come to rest on the bench (sim: {truth})")
    arm.line(bench, above(bench, 0.30), "the fork up out of its hole")
    arm.home("home, with the fork")
    arm.to(above(stand, FORK_ABOVE), "over the fork's stand")
    arm.line(above(stand, FORK_ABOVE), above(stand, 0.002), "put the fork down")
    knob._still(hw, 0.5)
    arm.line(above(stand, 0.002), above(stand, FORK_ABOVE), "out of the fork")
    arm.home()
    truth = (dt._truth(hw) or {}).get("tools")
    if truth is not None:
        on = np.subtract(truth["module_hole"][:2], dm.BENCH)
        log.info("sim: the module's hole %.0f mm from the bench's spot, %.0f mm above the table; "
                 "holding %s", 1000 * np.linalg.norm(on),
                 1000 * (truth["module_hole"][2] - dm.TABLE_TOP), truth["holding"])  # fmt: skip
        if truth["holding"]:
            raise DoorError(f"the {truth['holding']} still on the arm (sim: {truth})")
    return {"hole": np.round(hole, 4).tolist(), "roll_deg": roll, "truth": truth}


def run(hw, cell: DoorCell, cabinet: dict | None, p, inward, speed: float, slow: float,
        confirm=None) -> dict:  # fmt: skip
    """Both jobs, the door's pose from the inner face (``door_pose``)."""
    arm = Arm(hw, speed, slow, confirm or (lambda step: None))
    d, out = door_pose(cell, cabinet, p, inward)
    out["nut"] = nut(hw, arm, d)
    out["module"] = module(hw, arm, d)
    log.info("the nut and the module: done (%s)", {k: v for k, v in out.items()})
    return out
