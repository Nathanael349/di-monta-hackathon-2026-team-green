"""
Open the cabinet door: push the top of the knob back to release the latch, grip the door's front
with the suction cup (Schmalz ECBPi) and swing it open.

    python -m team_solution.door --url http://localhost:8081     the MuJoCo cell (make mujoco)
    python -m team_solution.door --url http://localhost:8080     the robot: YOUR SLOT ONLY
    python -m team_solution.door --dry-run --confirm             approach poses only, no contact
    python -m team_solution.door --scale 0.1 --confirm           new motions: 10 %, 50 %, 100 %

It talks to the hardware server only through ``HardwareClient`` (move_joints, move_path,
gripper, state), so the simulation and the robot get the same commands. Where the door and the
knob are comes from a cell file in the robot's base frame (``door_cell.json``, measured from the
CAD by ``make door-cell``), not from the simulation. The MuJoCo cell also reports the door's
true state in ``state()["door"]``; the robot doesn't, so there the door is assumed to pop
``pop_deg`` open (planned ``POP_MARGIN`` less) and the checks that need the truth are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from team_solution.geometry import ik, matrix_to_posture, rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

CELL_FILE = Path(__file__).with_name("door_cell.json")
HOME = [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]
SPEED, SLOW = 0.6, 0.15  # rad/s: free moves, moves in contact
OPEN_DEG = 80.0
KNOB_PUSH = 0.006  # m the cup pushes the knob's top back
KNOB_TILT = np.radians(30)  # the cup turned away from the door, which it would hit
KNOB_SEED = [0.77, -0.77, 1.38, -3.75, -0.25, 3.14]  # IK seed: elbow up, camera away from the door
POP_MARGIN = 2.0  # deg: unmeasured, plan the door this much less open than it pops. The cup
# then presses the free door back a little, rather than stopping short of it and not gripping
FOLD = [-2.0, 2.8, -0.8, -np.pi / 2, 0.0]  # joints 2-6: the arm within 0.4 m of its axis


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
    cup_length: float  # flange -> cup tip along the flange's z
    pop_deg: float  # how far the door springs open when the latch releases

    @classmethod
    def load(cls, path: str | Path = CELL_FILE) -> DoorCell:
        raw = json.loads(Path(path).read_text())
        return cls(**{k: np.asarray(raw[k], float) if k not in ("cup_length", "pop_deg")
                      else float(raw[k]) for k in cls.__dataclass_fields__})  # fmt: skip

    def door_frame(self, deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Door frame (origin, rotation) with the door open ``deg``."""
        return self.hinge, self.door_rot @ rotvec_to_matrix(self.hinge_axis * np.radians(deg))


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


def _ik(poses, seed) -> list[list[float]]:
    out = []
    for t in poses:
        q = ik(matrix_to_posture(t), seed)
        if q is None:
            raise DoorError(f"no IK solution for the cup at {np.round(t[:3, 3], 3)}")
        q = np.asarray(seed) + (np.asarray(q) - seed + np.pi) % (2 * np.pi) - np.pi  # nearest turn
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


def plan_door(cell: DoorCell, start_deg: float, seed) -> dict:
    """Joints to grip the door at ``start_deg`` and swing it to ``OPEN_DEG``, 2 deg per waypoint."""

    def on_door(deg: float, off: float, shift=(0, 0, 0)) -> np.ndarray:
        p, r = cell.door_frame(deg)
        return _pose(cell, p + r @ (cell.grab + cell.normal * off) + shift, -(r @ cell.normal),
                     [0, 0, 1])  # fmt: skip

    angles = np.r_[np.arange(start_deg, OPEN_DEG, 2.0), OPEN_DEG]
    swing = [on_door(deg, 0.002) for deg in angles]
    q = _ik([on_door(start_deg, 0.25), on_door(start_deg, 0.05), *swing], seed)
    leave = _ik([on_door(OPEN_DEG, 0.12), on_door(OPEN_DEG, 0.4, (0, 0.2, 0.2))], q[-1])
    return {"approach": q[:2], "swing": q[2:], "leave": leave}


# ---------------------------------------------------------------- running


def _check(result: dict, what: str) -> dict:
    if result.get("status") not in ("arrived", "done"):
        raise DoorError(f"{what}: {result.get('status')} {result.get('reason')}")
    log.info("%s: %s", what, result.get("status"))
    return result


def _door(hw) -> dict | None:
    """The door's state if the server knows it (the MuJoCo cell), else None (the robot)."""
    return hw.state().get("door")


def open_door(
    hw: HardwareClient, cell: DoorCell, dry_run: bool = False, confirm=None, scale: float = 1.0
) -> dict:
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods). ``confirm(step)`` is
    called before each stage; it may raise to stop. ``dry_run``: approach poses only, no contact.
    ``scale``: speed factor (the rule for new motions: 0.1, then 0.5, then 1). Returns the door's
    state where the server reports it.
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    fast, slow = SPEED * scale, SLOW * scale
    knob = plan_knob(cell)
    log.info("door: %s", _door(hw) or "not measured on this cell")
    confirm("home")
    _check(hw.move_joints(HOME, speed=fast), "home")
    confirm("to the knob (10 cm off)")
    _check(hw.move_joints(knob[0], speed=fast), "knob approach")
    if dry_run:
        door = plan_door(cell, 0.0, knob[0])  # the door shut: 25 cm off it
        confirm("to the door (25 cm off)")
        _check(hw.move_joints(door["approach"][0], speed=fast), "door approach")
        confirm("home")
        _check(hw.move_joints(HOME, speed=fast), "home")
        return _door(hw) or {}
    confirm("turn the knob: push its top back")
    _check(hw.move_path(knob[1:3], speed=slow), "knob turned")
    _check(hw.move_path([knob[1], knob[0], knob[3]], speed=slow), "clear of the door")
    door = _door(hw)
    if door is None:
        start = cell.pop_deg - POP_MARGIN
        log.info("door: assumed %.0f deg open (not measured)", start)
    elif door["locked"]:
        raise DoorError("the latch didn't release")
    else:
        start = door["deg"]
        log.info("door: %s", door)
    q = plan_door(cell, start, knob[3])
    confirm(f"grip the door at {start:.1f} deg")
    _check(hw.move_joints(q["approach"][0], speed=fast), "door approach")
    _check(hw.move_path([q["approach"][1], q["swing"][0]], speed=slow), "on the door")
    _check(hw.gripper("close"), "vacuum on")
    door = _door(hw)
    if door is not None and not door["gripped"]:
        hw.gripper("open")
        raise DoorError("the cup didn't grip the door")
    confirm(f"swing it open to {OPEN_DEG:g} deg")
    _check(hw.move_path(q["swing"][1:], speed=slow), "swung open")
    _check(hw.gripper("open"), "vacuum off")
    _check(hw.move_path(q["leave"], speed=slow), "off the door")
    confirm("fold in, turn past the open door, home")
    pan = hw.joints()[0]
    _check(hw.move_path([[pan, *FOLD], [0.0, *FOLD], HOME], speed=fast), "home")
    door = _door(hw) or {}
    log.info("door: %s", door or "not measured on this cell")
    return door


def _ask(step: str) -> None:
    if input(f"next: {step}. Enter = go, anything else = stop > ").strip():
        raise DoorError(f"stopped before: {step}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team_solution.door", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="door and knob in the base frame (.json)")
    ap.add_argument("--dry-run", action="store_true", help="approach poses only, no contact")
    ap.add_argument("--confirm", action="store_true", help="ask before each stage")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(args.url)
    try:
        cell = DoorCell.load(args.cell)
        open_door(hw, cell, args.dry_run, _ask if args.confirm else None, args.scale)
    except (DoorError, HardwareError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
