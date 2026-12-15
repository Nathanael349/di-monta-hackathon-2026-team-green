"""
Open the cabinet by its T-handle lock with the OnRobot 2FG7: see the knob, grip it on its axis,
turn it, and pull the door open by it in one grip.

The lock sits on the door's lock-side edge, where the CAD has its knob: a T, a black bar on a stem
out of the edge, the stem (the knob's axis, square to the edge) in the bar's middle and the lock's
silver key cylinder (the "disc") on the bar's front, on the axis. Its sizes, and the 2FG7's as
mounted, are ``knob.yaml``: change them there when measured (the MuJoCo cell reads the same
file). One image gives only the direction to the disc; the edge's plane, from the CAD, gives the
distance: the disc's centre is where the camera's ray through its pixel meets the plane of the
disc's face, ``disc_height_mm`` above the edge ("Plane-Constrained Monocular Grasping of a
T-Handle Cabinet Lock"). The plane's normal is the knob's axis; the bar's direction in the image
gives how the fingers turn. No depth: the D455 reads none this close. The disc is found with
OpenCV: ``HoughCircles``, then an ellipse fitted to its outline.

What the real cell showed (slot 10.12., ``data/session_20261210``) is built in: the fingertips
160 mm out, the server reading the gap + 33.9 mm, the lock turning only clockwise and stopping
at ~9.4 deg, the near look slanted, and the door opened chunk by chunk from the gripper's pose.

1. **far look**: the camera 45 cm from where the CAD has the knob, slanted 30 deg towards the
   robot (square is out of reach): the disc, the bar
2. **near look**: 30 cm, the same slant, in front of what the far look found: the same, again
   (they must agree)
3. **grip**: the fingers on the bar's sides, the gripper's axis on the knob's; in straight along
   it, close, check the width (``reading_mm``: the bar's, plus what the server adds)
4. **turn** the knob clockwise, a degree at a time, until the force rises (its end stop) or
   ``TURN``; less than ``TURN_MIN``: it didn't open
5. **open**: pull the door round its hinge to ``MAX_OPEN``, holding the knob all the way, in 5 deg
   chunks of 0.5 deg waypoints, each planned from where the arm is; the door's angle from the
   gripper's pose. Each chunk is watched (force change, safety, the motion's status); the grip
   after each: slipping, it squeezes harder once; lost, it lets go and stops. At the end it lets
   go, backs off straight out and goes home

The free moves (home, to the looks, to the grip, home again) are planned by ``planner`` (MoveIt:
``team_green_ros``'s ``knob_task``) around the cell; without one they are joint moves. The moves
in contact are straight lines and arcs, solved here and checked for collisions by
``mujoco_cell.knob_plan``.

    python -m team_solution.knob --url http://localhost:8081      the MuJoCo cell (make mujoco-knob)
    python -m team_solution.knob --url http://localhost:8080      the robot: YOUR SLOT ONLY

It talks to the hardware server only through ``HardwareClient``: the simulation and the robot get
the same commands.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from team_solution import door as dt
from team_solution.door import CELL_FILE, HOME, DoorCell, DoorError, Planner, _check, _go, _solve
from team_solution.geometry import fk_matrix, matrix_to_rotvec, rotvec_to_matrix
from team_solution.hw_client import HardwareClient, HardwareError

log = logging.getLogger(__name__)

# --- the lock, as the task knows it: the CAD and knob.yaml. The MuJoCo cell builds its own from
# the same: mujoco_cell.world.THANDLE_*; a test keeps the two the same. Door frame (m): x out of
# the lock-side edge, y up, z out of the front. The lock's frame: z its axis (out of the edge), y up
AXIS_DOOR = np.array([0.605, 1.245, 0.0375])  # where the axis meets the edge: the CAD's stem
LOCK_ROT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # lock -> door frame
KNOB_FILE = Path(__file__).with_name("knob.yaml")


def knob_size(path=KNOB_FILE) -> dict:
    """``knob.yaml`` in m: ``width``, ``length``, ``thickness`` (the bar), ``disc_height`` (the
    disc's face above the edge), ``disc_diameter``; the 2FG7's ``gripper_tips`` (flange ->
    fingertips) and ``gripper_open_gap`` (the fingers' gap, open)."""
    import yaml

    return {k[:-3]: float(v) / 1000 for k, v in yaml.safe_load(Path(path).read_text()).items()}


_SIZE = knob_size()
BAR_W, BAR_L, BAR_D = _SIZE["width"], _SIZE["length"], _SIZE["thickness"]  # the bar
DISC_D = _SIZE["disc_diameter"]
H_FACE = _SIZE["disc_height"]  # the edge -> the disc's face, along the axis
DISC_T = 0.001  # the disc proud of the bar (mujoco_cell.world.THANDLE_DISC_T)
# REAL 10.12.: the lock turns clockwise seen from the robot (- about the axis out of the edge);
# counter-clockwise it is blocked at once (a protective stop). It was open at 9.4 deg, where it
# went stiff: its end stop. So: turn up to TURN, a TURN_STEP at a time, and stop when the force
# rises by TURN_FORCE (the end stop); less than TURN_MIN turned: it didn't open
TURN = np.radians(-15.0)
TURN_MIN = np.radians(7.0)
TURN_FORCE = 50.0  # N, the change from the turn's start (the real run's limit)
# N m about the knob's axis: held square, the end stop pushes back as a twist about the
# gripper's own axis: torque at the flange, hardly any force (the real run, slanted 10 deg, saw
# it as 123 N). Only about the axis: the latch letting go pops the door, a torque across it (sim:
# 3.7 N m). And above the trend of the turn's first degrees, not its level: turned about an axis
# off the knob's (ICP's yaw 1 deg off), the torque grows with the angle (the rigid sim: 0.9 N m
# per deg), as it does with the knob's spring; the end stop is where it gets stiffer. GUESS: the
# sim's end stop is 2.5 N m above the trend by 1 deg past it; check the real lock on the robot
TURN_TORQUE = 1.5
TURN_TREND = np.radians([1.0, 4.0])  # the trend fitted over this much of the turn (the knob free)
TURN_EARLY = 4.5  # N m: before the trend is known, the most it may rise (blocked, not turning)
# turned back off the end stop: none. REAL 11.12.: eased off, the latch caught again; held at the
# end stop it opened (14.12.: every run that opened held it). The end stop's strain then reads as
# force (14.12.: ~44 N): --bug-fixes takes the baseline again once the door moves. (The sim eased
# 1.5 deg: there the strain loaded the grip, ~60 N along the fingers, and with 60 N it slipped)
EASE = 0.0
TURN_SPEED = 0.05  # rad/s: slow, so the force is seen rising before it is high (REAL: 123 N)

# --- the 2FG7 as on the cell: fingers inwards, the server's readings offset (knob.yaml)
TIPS = _SIZE["gripper_tips"]  # REAL: flange -> fingertips, 160 mm (mujoco_cell.world.TWOFG_TIP)
OPEN_MM = _SIZE["gripper_open_gap"] * 1000  # REAL: the fingers' gap, open (37.1 mm)
# the server's width_mm - the real gap: 0 on the robot's since 14.12. (it reports the gap, 0-37
# mm); 33.9 on the old one, as in the sim (33-71: its range set for fingers outwards).
# ``reading_from`` sets it from the server's range
READING_MM = 0.0
READING_SET: float | None = None  # robot.yaml's gripper.reading_offset_mm: fixed (None: auto)
# REAL 14.12.: the 2FG7's grip_detected said False while it held the bar. Held: the real gap
# this wide at least (the bar 21.8 mm; closed on nothing: 0)
HELD_MM = 18.0
PAD_TIP = 0.006  # the TCP -> the fingertips
TCP_Z = TIPS - PAD_TIP  # flange -> the middle of the finger pads (mujoco_cell.world.TWOFG_TCP)
GRIP_TOL_MM = 1.5  # the reading against grip_mm(): REAL 21.8 mm against 21.75 expected
GRIP_FORCE = 80  # N, the server's most: REAL 10.12. 40 slipped from 70 deg; 14.12. 80 held
# 21.6 mm steady to 44 deg (60 never tried on the robot)
REGRIP_FORCE = 80  # N: the server's most (gripper.force_max), squeezed again when it slips
SLIP_MM = 1.0  # the reading this far under the grip's: the knob is slipping out (REAL: 56.2 ->
# 55.5 -> 55.1 -> 54.4 mm from 70 deg, lost at 80.7)
GRIP_SHORT = 0.0015  # the fingertips stop this far short of the bar's back: the pads on most of
# its thickness (6.5 of 8 mm), the tips ~1.6 cm off the door's edge (square, they don't swing
# nearer it). 5 mm short left 3 mm on the bar: the sim's least, a coin toss
GRIP_DEPTH = BAR_D - GRIP_SHORT  # the fingertips this far behind the bar's front

# --- the looks and the moves
FAR, NEAR = 0.45, 0.30  # m: camera -> the disc
# the far look is slanted towards the robot (the door's front) by this: square at 45 cm is
# beyond the UR20's reach. Within MAX_VIEW. The near look is square to the knob, NEAR_SQUARE
# out (the disc a circle, the plane's offset no longer moving it sideways); where that is out of
# reach (the arm at full stretch: the cabinet further away), slanted as the far one, NEAR out.
# REAL: 22 cm square was out of reach; 18 cm is in reach where the cabinet stood on 10.12.
FAR_SLANT = np.radians(30)
NEAR_SQUARE = 0.18
AGREE = 0.010  # m: the near look may move the knob this far from the far look's, no further
PRE = 0.08  # m: the bar's front -> the fingertips, before going in
# The knob's depth along its axis is felt, not seen: the square near look can't see it, and
# the D455 has no depth at 18 cm. The plane's depth comes from ICP: 5 mm off and the fingers
# close on nothing; a 1 deg yaw of the cabinet is ~12 mm at the knob (0.68 m from its foot), and
# too deep they touch the plate and the knob won't turn. So the closed fingers touch the disc's
# face first (REAL 10.12.: the first approach stopped on 32 N where the fingers met the knob)
TOUCH_SHORT = 0.015  # m: fast in to this far short of where the face should be, then slow
TOUCH_OVER = 0.015  # m: past it at most (the plane this far off: no knob there)
# REAL 11.12.: the knob has play along its axis: pushed into the door with ~18 N it slides in,
# and pushed in too far the lock is keyed: only a key opens the door. Every push on the knob's
# face stays well under KNOB_SLIDE: the stop comes ~0.1 s late (the sim at 4x: 0.2 s), and in
# that time the arm presses on: at 0.02 rad/s (~16 mm/s) the sim's knob slid 1.6 mm in at rate 4
# and 3.7 mm (keyed) at rate 8 from a 12 N stop. Slow (~3 mm/s) and stopped at 8 N
KNOB_SLIDE = 18.0  # N
TOUCH_FORCE = 8.0  # N: the force change that stops the slow move in (REAL noise at rest 1-4 N)
TOUCH_SEEN = 4.0  # N: backing off, the face is where the force falls under this
TOUCH_BACK_SPEED = 0.002  # rad/s: off the face, slow, stopped once the force lets go (a stop
# ~0.1 s late: ~0.3 mm. Was 0.25 mm steps, each a move of its own: some 20 s)
TOUCH_SPEED = 0.004  # rad/s: ~3 mm/s at the fingertips (KNOB_SLIDE)
# the grip, the knob off sideways (the fingers close across the bar): a look's error the touch
# doesn't see. Open (37 mm, the bar 22) the fingers take it up to 7.5 mm off; closed off-centre,
# the near finger meets the bar first and both stop: the gap is the bar + twice the offset, the
# force on the tool towards the bar (REAL 10.12.: 53.2 mm read, 25 N sideways). Further off, an
# open finger meets the bar's front on the way in: back out and try beside it.
GRASP_FORCE = 12.0  # N: the way in stopped by this (an open finger on the bar's front)
GRASP_SHORT = 0.005  # m: the fingertips fast to this far short of the disc's face, then slow
SEARCH = 0.015  # m sideways, then twice that, each way: where a blocked way in is tried again
SHIFTS = (0.0, SEARCH, -SEARCH, 2 * SEARCH, -2 * SEARCH)
EDGE_DEEPER = 0.010  # m: an open touch this much deeper than another met the door's edge, the bar
# astride the fingers, not the bar's front (~20 mm in front of the edge: sim 20.3, REAL: measure)
# The knob's depth from the lock's plate, not its face (REAL 14.12.: the knob has play along its
# axis, the closed fingers pressed it in; the run that held to 44 deg didn't touch it): the open
# fingers, astride the bar, in until their tips meet the plate (fixed to the door: nothing moves),
# the disc's face then FACE_ABOVE_PLATE in front of it. The closed touch on the disc only where
# no plate is met, or the grip after it isn't on the bar.
PLATE_T = 0.003  # the plate's thickness on the edge (mujoco_cell.world.THANDLE_PLATE)
FACE_ABOVE_PLATE = H_FACE - PLATE_T  # the plate -> the disc's face, along the axis. REAL: MEASURE
# (knob.yaml's disc_height_mm is a GUESS; 14.12. the open fingers went 22 mm past the face, as
# touched, and met nothing: it is more than this). Off, the grip misses the bar: the closed touch
PLATE_TOL = 0.010  # m: an open touch this much shallower than the plate met the bar's front
PLATE_OVER = 0.015  # m: past where the plate should be at most
SIDE_FORCE = 10.0  # N: closed off-centre, the sideways force tells the side above this
CENTRE_TRIES = 3  # closes off-centre, each followed by a move sideways, then give up
# the gripper holds the knob square: its axis on the knob's, to 2 deg. Turning the knob is then
# (nearly) a turn of wrist 3 alone, and the fingers lie flat on the bar's sides: nothing wedges
# them at its corners. Not 0: exactly square, the door's swing takes wrist 5 through its
# singularity (joint 5 at 0) and folds the elbow until the forearm is 1.1 cm from wrist 2 at 80
# deg; from 2 deg on it keeps 1.8 cm. (It was 10 deg, when square was thought out of reach.)
# It comes in straight along the axis; where that is out of reach (8 cm out along the axis is
# beyond full stretch when the cabinet stands as the CAD has it, not as it stood on 10.12.), it
# slides onto the bar along its length from SLIDE below, square all the way
APPROACH = np.radians(2)
SLIDE = 0.15  # m: shorter, the move to its start passes the knob closer than 1.5 cm
IN_STEP = 0.01  # m between waypoints of the straight moves
TURN_STEP = np.radians(1)
# the door: chunks of CHUNK_DEG, a waypoint every SWING_STEP, each chunk planned from where the
# arm really is and the door's angle measured from the gripper's pose. REAL: a whole path planned
# in advance in 1 deg steps flipped the wrist near 42 deg (joint 5 down to 2.3 deg); this went
# through. A chunk stops when the force changes by FORCE_LIMIT from its start: the UR20's
# estimate drifts ~30 N in slow moves (payload 0), so changes, never values
# Between two waypoints the arm moves joint-linearly: the gripper leaves the door's arc a little
# and pulls on the knob across it. Finer waypoints keep it on the arc, the force flat. In the sim
# (held square, as-found cabinet), the peak per chunk: 0.5 deg / 2 deg joints: mean 20 N, max 34;
# 0.25 / 1: mean 6 N, max 13; 0.1 / 0.5: mean 4 N, max 13 (not worth 2.5x the waypoints)
SWING_STEP = 0.25  # deg
JOINT_STEP = np.radians(1.0)  # the most any joint moves between two waypoints of the door's arc
CHUNK_DEG = 5.0
FORCE_LIMIT = 70.0  # N
# The hinge, corrected from the force as the door opens (HingeFit). The arm holds the knob on an
# arc about the hinge from ICP; where that hinge is off by d, the arc leaves the door's by
# d.(u(a) - u0) (u: hinge -> knob, square to the axis), and the door pushes the knob back
# along u. After each chunk, that radial force (its change since the door was shut: the robot's
# estimate drifts) over the stiffness gives how far off the arc the knob is; a least squares fit
# of all the chunks so far, held to the ICP hinge, moves the hinge. The stiffness is measured on
# the door (PROBE): the sim's grip is rigid (~80 N/mm: 1 cm hinge error, 71 N by 5 deg); the
# real one is softer (pads, fingers, the hinge's play: 10.12. went to 80 deg with <= 54 N)
# The knob must never be pressed into the door (KNOB_SLIDE): REAL 11.12. (open3) the radial
# force stayed at 14-19 N from 6 to 21 deg however far the fit moved the hinge (to 34 mm off,
# where it stopped): the knob was sliding in, the force no longer told the arc's error, and the
# fit, reading it as one, ran away. So each chunk is watched for the knob pressed in (``Pressing``:
# stopped over PUSH_STOP, the arm backs out along u till it pulls), the arc is aimed to pull it
# out a little (PULL: the knob on its outer stop, where the force is linear in the arc's error),
# and the stiffness is probed outwards only.
# 15.12.: 8 N stopped the door at 16 deg on ~10 N pushes: 20
PUSH_STOP = 20.0  # N: the radial force pressing the knob in (since shut) that stops a chunk
PULL = 4.0  # N: the arc aimed to pull the knob out this much (the fit's zero, moved out)
HINGE_SIGMA = 0.010  # m: how far ICP's hinge may be off (1 sigma): the prior's weight
FORCE_SIGMA = 5.0  # N: the force's noise and drift between two chunk ends (1 sigma). REAL: the
# estimate drifts ~30 N in long slow moves with payload_kg 0: set the payload
HINGE_MAX = 0.03  # m: the most the hinge is moved from ICP's; further, ICP is wrong: stop
BUG_FIXES_HELP = (
    "14.12.'s fixes: the force's baseline taken after the first chunk (the latch "
    "let go), each chunk of the door's arc from where the gripper is"
)
FIRST_DEG = 2.0  # deg: the first chunk, short: the force rises fast if the hinge is far off
PROBE = 0.0002  # m: the knob moved this far out along u (never in) for the stiffness; up to
PROBE_MAX = 0.002  # m, doubled until the force changes by PROBE_FORCE
PROBE_FORCE = 8.0  # N
STIFF = (2e3, 5e5)  # N/m: the stiffness measured is held within these (2 N/mm .. 500 N/mm)
RETRIES = 10  # force stops in a row opening the door, each refitting the hinge (15.12.: 3 -> 10)
POLL = 0.05  # s between looks at the robot during a watched move
START_WAIT = 30.0  # s: a watched path not begun by then is an error (the server checks it first)
MAX_OPEN = 90.0  # deg: the door is pulled this far before the fingers let go
BACK_FORCE = 25.0  # N: open_by_knob's back_deg: the door back stops at this force change
LEAVE = 0.12  # m straight out of the knob after letting go
# The force estimate's drift with the arm's pose (REAL 11.12., payload_kg 0: z -40 N over the
# swing; the radial force read 33-45 N at 30-45 deg, more than the knob's friction allows).
# ``--measure-drift FILE``: after letting go, the arm sweeps the door's arc back to shut and
# open again in free air, DRIFT_BACK out along the gripper's axis (the door stays open), still
# every DRIFT_STEP, and saves the force there. ``--drift FILE``: the next run takes the change
# since shut out of every force the door's correction reads (``Drift``)
DRIFT_STEP = 10.0  # deg
DRIFT_BACK = PRE + 0.011  # m: as far out as "in front of the knob" (LEAVE's 12: no IK, shut)
DRIFT_LIMIT = 30.0  # N: in free air the force barely changes; more: it touched something
DRIFT_EVERY = 5.0  # deg between waypoints: free air, joint-linear between them is fine (8 cm
# clear, knob_plan, as at 2 deg); the door's 0.25 deg took ~70 s to solve, 2 deg 18 s
SPEED, SLOW = 0.6, 0.12  # rad/s: free moves, moves in contact
ACC = 0.5  # rad/s^2 in a timed motion (the server's cap: 1.4)
TRAJ_DT = 0.02  # s between a timed motion's points (the server resamples to 50 Hz)
TRAJ_MAX = 50.0  # s: a timed motion longer than this goes in pieces (the server's most: 60)
# REAL 14.12.: servoj lags; at the trajectory's last point the server's stopj left the arm ~0.002
# rad short and every move read "failed stalled". The last point held this long more lets it get
# there (the slot's fix)
TRAJ_HOLD = 0.3  # s
# IK seed: the arm shape of the real grip (slot 10.12., deg 49.58 -27.27 45.54 160.71 31.47
# 3.64). From it the swing passes the wrist's singularity as the robot did (joint 5 down to ~2.5
# deg near 42 deg, joints 4 and 6 turning half a turn by 80 deg)
GRIP_SEED = [float(v) for v in np.radians([49.58, -27.27, 45.54, 160.71, 31.47, 3.64])]
# the far look's arm shape on the robot (slot 10.12., deg; the camera where it really is)
FAR_SEED = [float(v) for v in np.radians([36.86, -29.65, 45.61, 166.52, 25.05, -93.08])]
ROLL = 1.0  # +1: the fingers close along the bar's width one way, -1: the other
# --- perception
SCALE_TOL = 0.15  # the disc's size may be this far off what its distance predicts
MAX_VIEW = np.radians(35)  # the ray and the door's normal; more: a pixel moves the point a lot
UP_TOL = np.radians(15)  # the bar this far off upright: it's turned, or wrongly found
# 15.12.'s cabinet: a black swing handle on the black edge, which find_bar can't separate. True:
# a bar not found, or found off upright, is taken upright (the lock is shut), not an error
BAR_UPRIGHT = True
# False (15.12., robot.yaml knob.touch): no touches before the grip, straight in on the look's
# disc moved DEPTH_OFFSET along the way in (- : the face nearer than the look has it)
TOUCH = True
DEPTH_OFFSET = 0.0  # m
ROI = 0.06  # m round where the disc is expected, searched in the image
# what finds the key cylinder in the image: "net" (Rahul's centre detector, knob_net: the robot's
# frames), "opencv" (find_disc: the circle; the sim's plain disc, which the net doesn't know).
# The command lines set it (choose_detector: "auto", the net on the robot, OpenCV in the sim)
DETECTOR = "opencv"


# ---------------------------------------------------------------- geometry


def door_plane(cell: DoorCell, deg: float = 0.0) -> tuple[np.ndarray, float, np.ndarray]:
    """The door's lock-side edge at the lock: unit normal ``n`` (out of the edge: the knob's
    axis), ``d`` (``n.P = d`` for its points), and its up ``g`` (base frame)."""
    _, r = cell.door_frame(deg)
    n = r @ LOCK_ROT[:, 2]
    return n, float(n @ cell.door_point(AXIS_DOOR, deg)), r @ LOCK_ROT[:, 1]


def nominal_disc(cell: DoorCell) -> np.ndarray:
    """Where the CAD has the disc's centre (base frame)."""
    return cell.door_point(AXIS_DOOR + LOCK_ROT @ [0.0, 0.0, H_FACE])


def grip_mm(angle: float = APPROACH) -> float:
    """The real gap the fingers stop at: the bar's, closed on at ``angle`` (the way in's slant).
    Its long edges are round (a box between two cylinders, ``BAR_D`` across)."""
    return 1000 * ((BAR_W - BAR_D) * np.cos(angle) + BAR_D)


def reading_from(hw) -> float:
    """``READING_MM`` from the server's gripper (its external range's widest: the open gap
    reads as that), set and returned."""
    global READING_MM
    if READING_SET is not None:
        READING_MM = float(READING_SET)
        return READING_MM
    top = (hw.gripper_state().get("external_range_mm") or [0.0, OPEN_MM])[1]
    READING_MM = round(max(0.0, float(top) - OPEN_MM), 1)
    return READING_MM


def holding(g: dict) -> bool:
    """The fingers on the bar, by the width (``HELD_MM``), not the 2FG7's ``grip_detected``."""
    width = g.get("width_mm")
    return width is not None and width - READING_MM >= HELD_MM


def reading_mm(angle: float = APPROACH) -> float:
    """What the server reports when the fingers hold the bar: ``grip_mm`` + ``READING_MM``."""
    return grip_mm(angle) + READING_MM


def front(cell: DoorCell, deg: float = 0.0) -> np.ndarray:
    """The door's front (base frame): towards the robot when shut."""
    return cell.door_frame(deg)[1][:, 2]


def far_view(cell: DoorCell) -> np.ndarray:
    """The far look's direction from the knob to the camera: out of the edge, slanted
    ``FAR_SLANT`` towards the door's front (the robot)."""
    n, _, _ = door_plane(cell)
    return np.cos(FAR_SLANT) * n + np.sin(FAR_SLANT) * front(cell)


def way_in(cell: DoorCell, a, angle: float = APPROACH) -> np.ndarray:
    """The gripper's way in, from the knob out (unit, base frame): the knob's axis turned
    ``angle`` about the bar's length ``a``, towards the door's front."""
    n, _, _ = door_plane(cell)
    out = rotvec_to_matrix(np.asarray(a) * angle) @ n
    if out @ front(cell) < 0:
        out = rotvec_to_matrix(-np.asarray(a) * angle) @ n
    return out


def frame_of(x, z, p) -> np.ndarray:
    """4x4 with axes ``x`` (made square to ``z``), ``z`` and origin ``p``."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float) - np.dot(x, z) * z
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = p
    return t


def look_pose(target, n, up, dist: float, t_flange_cam) -> np.ndarray:
    """Flange pose (4x4) that puts the camera ``dist`` from ``target`` along ``n`` (unit),
    looking at it (its optical axis along ``-n``), the image upright (``up``)."""
    t_cam = frame_of(np.cross(-np.asarray(up), -np.asarray(n)), -np.asarray(n),
                     np.asarray(target) + dist * np.asarray(n))  # fmt: skip
    # OpenCV: x right, y down, z forward; x = y cross z with y = -up
    return t_cam @ np.linalg.inv(t_flange_cam)


def tool_pose(tcp, n, a) -> np.ndarray:
    """Flange pose (4x4) for the 2FG7's TCP at ``tcp``, its axis along ``-n`` (in), the
    fingers closing along ``a``."""
    t = frame_of(a, -np.asarray(n), tcp)
    t[:3, 3] -= TCP_Z * t[:3, 2]
    return t


def grip_point(disc, n) -> np.ndarray:
    """The TCP on the bar: on the axis, the fingertips ``GRIP_DEPTH`` in."""
    depth = DISC_T + GRIP_DEPTH - PAD_TIP
    return np.asarray(disc) - depth * np.asarray(n)


def about(axis_point, axis, angle: float) -> np.ndarray:
    """4x4: a turn of ``angle`` (rad) about the line through ``axis_point`` along ``axis``."""
    t = np.eye(4)
    t[:3, :3] = rotvec_to_matrix(np.asarray(axis, float) / np.linalg.norm(axis) * angle)
    t[:3, 3] = np.asarray(axis_point) - t[:3, :3] @ axis_point
    return t


def door_motion(cell: DoorCell, deg: float) -> np.ndarray:
    """4x4: how a point on the shut door moves when the door opens ``deg``."""
    p, r1 = cell.door_frame(deg)
    _, r0 = cell.door_frame(0.0)
    t = np.eye(4)
    t[:3, :3] = r1 @ r0.T
    t[:3, 3] = p - t[:3, :3] @ p
    return t


# ---------------------------------------------------------------- the planner's scene

# the 2FG7 for a planner (MoveIt), tool0 frame: mujoco_cell.world.TWOFG_*; the fingers open
TWOFG_FINGER = (0.008, 0.018, 0.045)
TWOFG_BODY = (0.090, 0.071, TIPS - TWOFG_FINGER[2])
TWOFG_OPEN = OPEN_MM / 1000  # the fingers' gap, open
DOOR_EDGE = 0.6051  # door frame x: the CAD's rocker knob sticks out past here, our lock hasn't one


def tool_shapes(scene) -> dict:
    """The 2FG7 (body, fingers open) and the D455 (``scene.tool``'s) on tool0, for MoveIt."""
    from team_solution.scene import Box

    bx, by, bz = TWOFG_BODY
    fx, fy, fz = TWOFG_FINGER
    out = {"twofg_body": Box(np.array(TWOFG_BODY), np.array([0, 0, bz / 2]), np.eye(3))}
    for name, side in (("finger_a", 1), ("finger_b", -1)):
        pos = np.array([side * (TWOFG_OPEN + fx) / 2, 0, bz + fz / 2])
        out[name] = Box(np.array(TWOFG_FINGER), pos, np.eye(3))
    out["d455"] = scene.tool["d455"]
    return out


def lock_shapes(cell: DoorCell, cabinet=None, deg: float = 0.0) -> dict:
    """The lock on the door open ``deg`` (plate and upright bar as one box), for MoveIt."""
    from team_solution.scene import Box

    c = cell if cabinet is None else cell.moved(np.asarray(cabinet, float))
    origin, r = c.door_frame(deg)
    size = np.array([0.050, max(0.110, BAR_L), H_FACE])
    centre = AXIS_DOOR + LOCK_ROT @ [0.0, 0.0, H_FACE / 2]
    return {"lock": Box(size, origin + r @ centre, r @ LOCK_ROT)}


def without_rocker(scene):
    """``scene`` (``CellScene``) with the CAD's rocker knob taken off the door's edge: our lock,
    the T-handle, is there instead (``lock_shapes``)."""
    import dataclasses

    v, f = scene.door
    keep = ~(v[f][:, :, 0] > DOOR_EDGE).any(axis=1)
    return dataclasses.replace(scene, door=(v, f[keep]))


# ---------------------------------------------------------------- perception


def project(p, t_base_cam, k: dict) -> np.ndarray:
    """Pixel (u, v) of base-frame point ``p``."""
    c = np.linalg.inv(t_base_cam) @ np.r_[p, 1.0]
    return np.array([k["fx"] * c[0] / c[2] + k["cx"], k["fy"] * c[1] / c[2] + k["cy"]])


def ray_plane(u: float, v: float, k: dict, t_base_cam, n, d: float):
    """Where the camera's ray through pixel (u, v) meets the plane ``n.X = d``: ``(point, s, ray)``
    (base frame; ``s`` along the ray). Undistorted pixels."""
    r_c = np.array([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], 1.0])
    r = t_base_cam[:3, :3] @ (r_c / np.linalg.norm(r_c))
    o = t_base_cam[:3, 3]
    den = float(np.dot(n, r))
    if abs(den) < 1e-6:
        raise ValueError("the ray runs along the plane")
    s = (d - float(np.dot(n, o))) / den
    if s <= 0:
        raise ValueError("the plane is behind the camera")
    return o + s * r, s, r


def find_disc(color: np.ndarray, uv, r_px: float, half: int) -> dict | None:
    """
    The bright disc (the key cylinder) near pixel ``uv``, about ``r_px`` in radius, searched
    ``half`` px either side.
    OpenCV: ``HoughCircles`` (radius 0.7-1.3 ``r_px``) gives the candidates, bright inside; the
    best fits the expected radius and lies nearest ``uv``. Its centre is then refined to a fraction
    of a pixel by an ellipse (``fitEllipse``) fitted to the disc's outline (at a slant it is an
    ellipse, whose centre is the better estimate). ``None`` if there is none.
    """
    import cv2

    h, w = color.shape[:2]
    x0, y0 = max(0, int(uv[0] - half)), max(0, int(uv[1] - half))
    x1, y1 = min(w, int(uv[0] + half)), min(h, int(uv[1] + half))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    gray = cv2.cvtColor(np.ascontiguousarray(color[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2GRAY)
    blur = cv2.medianBlur(gray, 3 if r_px < 12 else 5)
    found = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=max(4.0, 3 * r_px),
                             param1=100, param2=max(6, int(0.6 * r_px)),
                             minRadius=max(2, int(0.7 * r_px)),
                             maxRadius=int(np.ceil(1.3 * r_px)) + 1)  # fmt: skip
    if found is None:
        return None
    best = None
    for cu, cv_, r in found[0]:
        yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
        dist = np.hypot(xx - cu, yy - cv_)
        inside, ring = gray[dist < 0.6 * r], gray[(dist > 1.3 * r) & (dist < 1.8 * r)]
        if inside.size == 0 or ring.size == 0 or inside.mean() < ring.mean() + 40:
            continue  # not a bright disc on something darker
        score = abs(np.log(r / r_px)) + np.hypot(cu + x0 - uv[0], cv_ + y0 - uv[1]) / half
        if best is None or score < best[0]:
            best = (score, cu, cv_, r, float(inside.mean()), float(ring.mean()))
    if best is None:
        return None
    _, cu, cv_, r, bright, dark = best
    # the outline: the disc's pixels, brighter than half-way to its surround, round the centre
    k = int(np.ceil(1.8 * r))
    xa, ya = max(0, int(cu) - k), max(0, int(cv_) - k)
    patch = gray[ya : int(cv_) + k + 1, xa : int(cu) + k + 1]
    mask = (patch > (bright + dark) / 2).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    near = [c for c in contours if len(c) >= 6
            and cv2.pointPolygonTest(c, (float(cu - xa), float(cv_ - ya)), False) >= 0]  # fmt: skip
    if near:
        (eu, ev), axes, _ = cv2.fitEllipse(max(near, key=cv2.contourArea))
        if min(axes) / max(axes) > 0.6:
            cu, cv_, r = eu + xa, ev + ya, float(np.sqrt(axes[0] * axes[1])) / 2
    return {"u": float(cu + x0), "v": float(cv_ + y0), "r": float(r), "brightness": bright}


def find_bar(color: np.ndarray, disc: dict, len_px: float) -> np.ndarray | None:
    """
    The bar's direction in the image (unit (du, dv), either way round: a T has no far end): the
    dark blob that holds the disc (OpenCV: threshold, ``connectedComponents``), its long side
    (``minAreaRect``). ``None`` if none is found.
    """
    import cv2

    h, w = color.shape[:2]
    half = int(1.3 * len_px)
    x0, y0 = max(0, int(disc["u"] - half)), max(0, int(disc["v"] - half))
    x1, y1 = min(w, int(disc["u"] + half)), min(h, int(disc["v"] + half))
    gray = cv2.cvtColor(np.ascontiguousarray(color[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2GRAY)
    cu, cv_ = disc["u"] - x0, disc["v"] - y0
    yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
    dist = np.hypot(xx - cu, yy - cv_)
    # the bar is the darkest thing round the disc: its level from a ring just outside the disc
    ring = gray[(dist > 1.3 * disc["r"]) & (dist < 1.8 * disc["r"])]
    if ring.size == 0:
        return None
    mask = ((gray < np.percentile(ring, 25) + 25) | (dist < 1.2 * disc["r"] + 1)).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask, connectivity=4)
    lab = labels[int(round(cv_)), int(round(cu))]
    ys, xs = np.nonzero(labels == lab)
    if lab == 0 or len(xs) > 6 * len_px**2:  # none, or leaked into the dark door: no outline
        return None
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if max(rw, rh) < 0.6 * len_px:
        return None
    t = np.radians(ang if rw >= rh else ang + 90.0)
    d = np.array([np.cos(t), np.sin(t)])
    return d


@dataclass
class Look:
    disc: np.ndarray  # the disc's centre (base frame)
    along: np.ndarray  # the bar's direction, axis -> far end, in the door's plane (base)
    distance: float  # camera -> disc along the ray (m)
    px: tuple  # (u, v, r)
    view_deg: float  # the ray against the door's normal


def choose_detector(hw, name: str = "auto") -> str:
    """Set ``DETECTOR``: ``name``, or for "auto" the net on the robot and OpenCV in the sim (the
    MuJoCo cell reports its door's truth, the robot doesn't)."""
    global DETECTOR
    if name == "auto":
        name = "opencv" if dt._truth(hw) is not None else "net"
    if name not in ("net", "opencv"):
        raise ValueError(f"detector {name!r}: net or opencv")
    DETECTOR = name
    log.info("the knob detector: %s", {"net": "the centre detector (knob_net)",
                                        "opencv": "OpenCV's circle (find_disc)"}[name])  # fmt: skip
    return name


_RING: list = []  # [model], loaded once; [None]: not available (no torch, no file)


def _ring(rgb: np.ndarray, uv, fx: float):
    """The ring model (vision/center_detector/ring.py) round the centre detector's pixel: the
    key cylinder's ring, refined by its edge, or ``None`` (no model, or it failed)."""
    import sys

    if not _RING:
        here = str(Path(__file__).resolve().parents[1] / "vision" / "center_detector")
        try:
            sys.path.insert(0, here)
            import ring

            _RING.append((ring, ring.load()))
            log.info("the ring model: %s", here)
        except Exception as err:  # noqa: BLE001  the demo goes on with the centre only
            log.warning("no ring model (%s): the centre detector's point only", err)
            _RING.append(None)
    if _RING[0] is None:
        return None
    import cv2

    ring, model = _RING[0]
    try:
        return ring.locate(model, cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]),
                                               cv2.COLOR_RGB2BGR), uv, fx)  # fmt: skip
    except Exception as err:  # noqa: BLE001
        log.warning("the ring model failed: %s", err)
        return None


def look(frame: dict, cell: DoorCell, guess, t_flange_cam=None, roi: float = ROI) -> Look:
    """
    The knob in one frame: the disc's pixel, its ray onto the door's plane shifted out to the disc's
    face (the CAD's ``cell``), and the bar's direction. ``guess``: where the knob is thought to
    be (base frame): the search starts at its pixel, ``roi`` (m) round it. Raises
    ``DoorError`` when a check fails: no disc, a size that doesn't fit its distance, too slanted
    a view, a bar off upright.
    """
    from team_solution.cabinet import flange_cam as hand_eye
    from team_solution.cabinet import frame_flange

    t_fc = hand_eye(frame) if t_flange_cam is None else np.asarray(t_flange_cam, float)
    t_bc = frame_flange(frame) @ t_fc
    k = frame["intrinsics"]
    n, d, up = door_plane(cell)
    d_face = d + H_FACE
    uv = project(guess, t_bc, k)
    s0 = float(np.linalg.norm(np.asarray(guess) - t_bc[:3, 3]))
    r_px = k["fx"] * DISC_D / 2 / s0
    half = int(k["fx"] * roi / s0)
    if DETECTOR == "net":  # the key cylinder's centre; its size isn't measured
        from team_solution import knob_net

        hit = knob_net.locate(np.asarray(frame["color"]), near=uv, radius=half)
        if hit is None:
            raise DoorError(f"the centre detector found no key cylinder within {roi * 100:g} cm "
                            f"of where the knob should be (pixel {uv.round()})")  # fmt: skip
        disc = {"u": hit.u, "v": hit.v, "r": None, "peak": hit.peak}
        rg = _ring(np.asarray(frame["color"]), (hit.u, hit.v), k["fx"])
        if rg is not None and rg.source != "disagree":  # the ring's centre (its size reads up
            # to ~17 % large on 10.12.'s frames: not used for the size check)
            disc.update(u=float(rg.center[0]), v=float(rg.center[1]))
            log.info("ring (%s): (%.1f, %.1f) px, r %.1f px, %.3f m by its size", rg.source,
                     *rg.center, rg.axes[0], rg.distance_m)  # fmt: skip
    else:
        disc = find_disc(np.asarray(frame["color"]), uv, r_px, half)
    if disc is None:
        raise DoorError(f"no bright disc within {roi * 100:g} cm of where the knob should be "
                        f"(pixel {uv.round()})")  # fmt: skip
    p, s, ray = ray_plane(disc["u"], disc["v"], k, t_bc, n, d_face)
    view = float(np.arccos(min(1.0, abs(float(np.dot(n, ray))))))
    if view > MAX_VIEW:
        raise DoorError(f"the knob is seen {np.degrees(view):.0f} deg off the door's normal")
    # the disc's mean radius in the image: its solid angle (cos of the ray against its normal)
    # over the pixel's (cos^3 of the ray against the optical axis): off the image's middle a
    # disc square to the camera looks bigger than at the middle (11 % at 25 deg)
    cos_b = float(np.dot(ray, t_bc[:3, 2]))
    expect = k["fx"] * DISC_D / 2 / s * np.sqrt(np.cos(view) / max(cos_b, 0.1) ** 3)
    if disc["r"] is None:  # the net: the size it should have there (find_bar's scale)
        disc["r"] = float(expect)
    elif abs(disc["r"] / expect - 1) > SCALE_TOL:
        raise DoorError(f"the disc is {disc['r']:.1f} px across, {expect:.1f} px expected at "
                        f"{s:.3f} m: a wrong blob, plane or calibration")  # fmt: skip
    way = find_bar(np.asarray(frame["color"]), disc, k["fx"] * BAR_L / s)
    if way is None:
        if not BAR_UPRIGHT:
            raise DoorError("no bar round the disc")
        log.warning("no bar round the disc: taken upright (BAR_UPRIGHT)")
        along = np.asarray(up, float)
    else:
        q, _, _ = ray_plane(disc["u"] + 20 * way[0], disc["v"] + 20 * way[1], k, t_bc, n, d_face)
        along = (q - p) / np.linalg.norm(q - p)
        along *= np.sign(along @ up) or 1.0  # the way that points up
    off = float(np.arccos(np.clip(along @ up, -1, 1)))
    if off > UP_TOL:
        if not BAR_UPRIGHT:
            raise DoorError(f"the bar is {np.degrees(off):.0f} deg off upright: turned already?")
        log.warning("the bar found %.0f deg off upright: taken upright (BAR_UPRIGHT)",
                    np.degrees(off))  # fmt: skip
        along = np.asarray(up, float)
    return Look(p, along, s, (disc["u"], disc["v"], disc["r"]), float(np.degrees(view)))


def detect(frame: dict, cell: DoorCell, guess, t_flange_cam=None,
           roi: float = ROI) -> tuple[Look | None, str]:  # fmt: skip
    """``look``, but a failed check is the reason (``(None, why)``), not an error."""
    try:
        return look(frame, cell, guess, t_flange_cam, roi), ""
    except (DoorError, ValueError) as err:
        return None, str(err)


def annotate(frame: dict, cell: DoorCell, guess, got: Look | None = None, why: str = "",
             t_flange_cam=None, label: str = "", roi: float = ROI) -> np.ndarray:  # fmt: skip
    """
    The frame's colour image (RGB) with what the detector did drawn on it: the search box round
    where the knob was expected (grey), the disc it found (green circle and centre) and the bar
    (green line through it), or why it found none (red). For RViz (``knob_task``), or to save.
    """
    import cv2

    from team_solution.cabinet import flange_cam as hand_eye
    from team_solution.cabinet import frame_flange

    img = np.ascontiguousarray(np.asarray(frame["color"])[..., :3]).copy()
    t_fc = hand_eye(frame) if t_flange_cam is None else np.asarray(t_flange_cam, float)
    t_bc = frame_flange(frame) @ t_fc
    k = frame["intrinsics"]
    grey, green, red = (170, 170, 170), (40, 230, 60), (255, 50, 50)
    font, lines = cv2.FONT_HERSHEY_SIMPLEX, [label] if label else []
    s0 = float(np.linalg.norm(np.asarray(guess) - t_bc[:3, 3]))
    if (np.linalg.inv(t_bc) @ np.r_[guess, 1.0])[2] > 0:  # in front of the camera
        uv, half = project(guess, t_bc, k), int(k["fx"] * roi / s0)
        c = tuple(int(round(x)) for x in uv)
        cv2.rectangle(img, (c[0] - half, c[1] - half), (c[0] + half, c[1] + half), grey, 1)
        cv2.drawMarker(img, c, grey, cv2.MARKER_TILTED_CROSS, 12, 1)
    if got is not None:
        u, v, r = got.px
        sh = 16  # sub-pixel drawing: 4 fractional bits
        cv2.circle(img, (int(u * sh), int(v * sh)), int(r * sh), green, 2, cv2.LINE_AA, 4)
        cv2.drawMarker(img, (int(round(u)), int(round(v))), green, cv2.MARKER_CROSS, 10, 1)
        ends = [project(got.disc + e * BAR_L / 2 * got.along, t_bc, k) for e in (-1, 1)]
        cv2.line(img, *(tuple(int(round(x)) for x in e) for e in ends), green, 2, cv2.LINE_AA)
        off = 1000 * float(np.linalg.norm(got.disc - nominal_disc(cell)))
        lines += [f"disc ({u:.1f}, {v:.1f}) px, r {r:.1f} px",
                  f"{got.distance:.3f} m away, {got.view_deg:.0f} deg off square",
                  f"{off:.1f} mm from the CAD's knob"]  # fmt: skip
    else:
        lines.append(why or "no knob")
    scale = img.shape[1] / 1280
    for i, text in enumerate(lines):
        org = (int(12 * scale), int((30 + 30 * i) * scale))
        cv2.putText(img, text, org, font, 0.7 * scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, font, 0.7 * scale, green if got is not None else red, 1,
                    cv2.LINE_AA)  # fmt: skip
    return img


# ---------------------------------------------------------------- the plan


def _chain(poses, seed, what: str, max_step: float = 0.35) -> list[list[float]]:
    """Joints for flange poses in order, each from the one before; a jump (an arm flip) stops."""
    out, q = [], list(seed)
    for i, t in enumerate(poses):
        nxt = _solve(t, q, what)
        if out and np.abs(np.subtract(nxt, q)).max() > max_step:
            raise DoorError(f"{what}: the arm would flip at waypoint {i}")
        out.append(q := nxt)
    return out


def line(a, b, step: float = IN_STEP) -> list[np.ndarray]:
    """Flange poses on the straight line from ``a`` to ``b`` (same rotation), ``a`` excluded."""
    n = max(1, int(np.ceil(np.linalg.norm(b[:3, 3] - a[:3, 3]) / step)))
    out = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        t = b.copy()
        t[:3, 3] = (1 - s) * a[:3, 3] + s * b[:3, 3]
        out.append(t)
    return out


@dataclass
class Plan:
    """Everything after the near look, solved before the fingers touch the knob."""

    pre: list[float]  # joints: in front of the knob
    approach: list[list[float]]  # straight in to the grip
    turn: list[list[float]]  # the knob turned ``TURN``, a waypoint per ``TURN_STEP``
    swing: list[list[float]]  # the door pulled open, a waypoint per ``SWING_STEP``
    angles: list[float]  # the door's angle at each swing waypoint
    leave: list[list[float]]  # straight out of the knob after letting go
    tcp: dict  # base-frame TCP positions: "pre", "grip" (logs, the 3D view)
    how: str = "along its axis"  # the way in: "along its axis" or "up along the bar"


def plan(cell: DoorCell, disc, along, seed=None, end_deg: float = MAX_OPEN,
         roll: float = ROLL, angle: float = APPROACH, whole: bool = True) -> Plan:  # fmt: skip
    """
    The grip, the turn, the swing and the way out, for the knob's disc at ``disc`` with the bar
    along ``along`` (base frame; from a look), the door's hinge from ``cell``. Each move continues
    from the one before (the arm keeps its shape); ``DoorError`` where it can't. ``whole``
    False: only the way in (the rest empty).
    """
    n, _, _ = door_plane(cell)
    a = np.asarray(along, float)
    axis = np.asarray(disc) - H_FACE * n  # the knob's axis at the door's edge
    way = way_in(cell, a, angle)
    close = np.cross(a, way)  # across the bar: the fingers close on its sides
    grip = grip_point(disc, n)
    t_grip = tool_pose(grip, way, roll * close)
    try:  # straight in along the axis
        t_pre = tool_pose(grip + (PRE + BAR_D / 2) * way, way, roll * close)
        pre = _solve(t_pre, seed or GRIP_SEED, "in front of the knob")
        approach = _chain(line(t_pre, t_grip), pre, "in to the knob")
        how = "along its axis"
    except DoorError:  # out of reach: onto the bar along its length, from below, square
        t_pre = t_grip.copy()
        t_pre[:3, 3] -= SLIDE * a
        pre = _solve(t_pre, seed or GRIP_SEED, "below the knob")
        approach = _chain(line(t_pre, t_grip), pre, "up onto the knob")
        how = "up along the bar"
    if not whole:
        return Plan(pre, approach, [], [], [], [], {"pre": t_pre[:3, 3], "grip": grip}, how)
    steps = np.r_[np.arange(TURN_STEP, abs(TURN), TURN_STEP), abs(TURN)] * np.sign(TURN)
    turns = [about(axis, n, s) @ t_grip for s in steps]  # all the way: the end stop comes first
    turn = _chain(turns, approach[-1], "turning the knob")
    held = turns[-1]
    swing, angles = arc(cell, held, 0.0, end_deg, turn[-1])
    out = door_motion(cell, end_deg) @ held
    away = out.copy()
    away[:3, 3] -= LEAVE * out[:3, 2]  # back along the gripper's axis
    leave = _chain(line(out, away), swing[-1], "off the knob")
    return Plan(pre, approach, turn, swing, angles, leave, {"pre": t_pre[:3, 3], "grip": grip},
                how)  # fmt: skip


# ---------------------------------------------------------------- running


def _timing(start, joints, speed: float, acc: float = ACC) -> list[tuple[list, list]]:
    """
    The joint path ``start`` -> ``joints`` timed for ``run_trajectory``: one motion, no stop at
    the waypoints (``move_path`` without a blend stops at each: the door's arc has one every
    0.25 deg). A trapezoid along the path: from rest, up to ``speed`` (rad/s, the fastest joint)
    at ``acc``, to rest; sampled every ``TRAJ_DT``. Split into pieces of at most ``TRAJ_MAX`` s,
    each from rest to rest (one long move: through its middle), the last point held ``TRAJ_HOLD``
    more. ``[]`` if there is nowhere to go.
    """
    pts = np.vstack([np.asarray(start, float), np.asarray(joints, float).reshape(-1, 6)])
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(pts, axis=0)).max(axis=1))]  # the fastest joint's
    length = float(s[-1])
    if length < 1e-6:
        return []
    v = 0.98 * speed  # the server's cap is checked per segment: keep under it
    v = min(v, np.sqrt(length * acc))  # short: no cruise
    ramp = v / acc
    total = 2 * ramp + (length - v * ramp) / v
    if total > TRAJ_MAX and len(pts) == 2:  # one long move (REAL 14.12.: home at 10 %, over
        # 60 s: HTTP 422): through its middle, then in two as below
        return _timing(pts[0], [(pts[0] + pts[1]) / 2, pts[1]], speed, acc)
    if total > TRAJ_MAX:  # in two, at the waypoint nearest the middle
        k = int(np.clip(np.searchsorted(s, length / 2), 1, len(pts) - 2))
        first = _timing(pts[0], pts[1 : k + 1], speed, acc)
        return first + _timing(pts[k], pts[k + 1 :], speed, acc)
    t = np.r_[np.arange(0.0, total, TRAJ_DT), total]

    def along(t):  # the trapezoid: how far along at time t
        up = np.minimum(t, ramp)
        down = np.clip(t - (total - ramp), 0.0, ramp)
        return (
            0.5 * acc * up**2
            + v * np.clip(t - ramp, 0.0, total - 2 * ramp)
            + (v * down - 0.5 * acc * down**2)
        )

    at = np.minimum(along(t), length)
    at[-1] = length
    q = np.column_stack([np.interp(at, s, pts[:, j]) for j in range(6)])
    t, q = np.r_[t, total + TRAJ_HOLD], np.vstack([q, q[-1]])  # the end held (TRAJ_HOLD)
    return [(t.tolist(), q.tolist())]


def _path(hw, joints, speed: float, what: str) -> None:
    """``joints`` from where the arm is, as one timed motion (``_timing``), waited for."""
    for times, q in _timing(hw.joints(), joints, speed):
        _check(hw.run_trajectory(times, q), what)


class ForceStopError(DoorError):
    """A watched move stopped because the force (or torque) changed by more than its limit."""

    def __init__(self, what: str, change: float, unit: str = "N"):
        word = "torque" if unit.startswith("N m") else "force"
        super().__init__(f"{what}: stopped, the {word} changed by {change:.1f} {unit}")
        self.change = change


def _force(hw) -> np.ndarray | None:
    """The robot's force and torque estimate (N, N m; base frame), if the server sends it."""
    f = hw.state().get("tcp_force")
    return None if f is None else np.asarray(f[:6], float)


def _still(hw, sec: float = 1.0, timeout: float = 10.0) -> None:
    """Wait until no joint has moved more than 0.02 deg for ``sec``."""
    last, since, t0 = np.asarray(hw.joints()), time.monotonic(), time.monotonic()
    while time.monotonic() - since < sec and time.monotonic() - t0 < timeout:
        time.sleep(POLL)
        q = np.asarray(hw.joints())
        if np.abs(q - last).max() > np.radians(0.02):
            last, since = q, time.monotonic()


def _watched(hw, joints, speed: float, what: str, limit: float, f0=None, check=None) -> float:
    """
    ``joints`` from where the arm is, timed (``_timing``), watched as on the robot (REAL 10.12.):
    stopped (``hw.stop``, ``ForceStopError``) when the force changes by more than ``limit`` N
    from ``f0`` (default: its start), or when
    ``check(state, force - f0)`` says so (returns ``(value, unit)``; ``None``: go on), an error
    on a safety stop or a failed motion. The server's "not_started" for a path the arm did run
    (it happened) is waited out: the caller measures where the arm is. Returns the peak change.
    """
    f0 = _force(hw) if f0 is None else f0
    peak = 0.0
    for times, q in _timing(hw.joints(), joints, speed):
        peak = max(peak, _watch(hw, times, q, what, limit, f0, check))
    return peak


def _watch(hw, times, joints, what: str, limit: float, f0, check) -> float:
    """One timed piece of ``_watched``."""
    peak, t0, began = 0.0, time.monotonic(), False
    end = np.asarray(joints[-1], float)
    r = hw.run_trajectory(times, joints, wait=False)
    while True:
        s = hw.state()
        began = began or bool(s.get("busy"))
        f = s.get("tcp_force")
        if f0 is not None and f is not None:
            df = np.asarray(f[:6], float) - f0[: len(f[:6])]
            change = float(np.linalg.norm(df[:3]))
            peak = max(peak, change)
            stop = (change, "N") if change > limit else check(s, df) if check else None
            if stop is not None:
                hw.stop()
                _still(hw, 0.5)
                raise ForceStopError(what, *stop)
        if s.get("safety_status_name", "NORMAL") != "NORMAL":
            raise DoorError(f"{what}: safety {s['safety_status_name']}")
        # done only once seen moving, or there: till the server takes the path (it checks it
        # first: seconds for a long one), /api/motion still holds the last move's "arrived"
        there = float(np.abs(np.asarray(s.get("joints", end), float) - end).max()) < 1e-3
        if not s.get("busy") and (began or there):
            m = hw.motion() or r or {}
            status = m.get("status")
            if status in ("arrived", "done"):
                return peak
            if status == "failed" and m.get("reason") == "not_started":
                log.warning("%s: the server says not_started; waiting till the arm is still", what)
                _still(hw)
                return peak
            if status not in (None, "running", "moving", "started"):
                raise DoorError(f"{what}: {status} {m.get('reason')}")
        elif not began and time.monotonic() - t0 > START_WAIT:
            m = hw.motion() or {}
            if m.get("status") == "failed" and m.get("reason") == "not_started":
                log.warning("%s: not_started and not moving: the caller replans", what)
                _still(hw)
                return peak
            if m.get("status") == "failed":  # refused: it says why
                raise DoorError(f"{what}: {m.get('status')} {m.get('reason')}")
            raise DoorError(f"{what}: the path didn't start within {START_WAIT:g} s")
        time.sleep(POLL)


class EndStop:
    """
    ``_watched``'s check for the knob's turn: the torque about its axis ``n`` against how far the
    flange has turned from ``t_grip`` about it. Over ``TURN_TREND`` the trend (a line) is fitted;
    past it, the end stop is the torque ``TURN_TORQUE`` above that line. Before, only a rise of
    ``TURN_EARLY`` (the knob blocked).
    """

    def __init__(self, n, t_grip) -> None:
        self.n, self.t_grip = np.asarray(n, float), np.asarray(t_grip, float)
        self.seen: list[tuple[float, float]] = []  # (rad turned, N m)
        self.line: tuple[float, float] | None = None

    def turned(self, joints) -> float:
        r = fk_matrix(joints)[:3, :3] @ self.t_grip[:3, :3].T
        return float(matrix_to_rotvec(r) @ self.n) * np.sign(TURN)  # + the way it turns

    def __call__(self, state: dict, df) -> tuple[float, str] | None:
        if len(df) < 6:
            return None
        a, tau = self.turned(state["joints"]), float(df[3:6] @ self.n)
        self.seen.append((a, tau))
        if self.line is None:
            fit = [(x, y) for x, y in self.seen if TURN_TREND[0] <= x <= TURN_TREND[1]]
            if a > TURN_TREND[1] and len(fit) >= 3:
                x, y = np.array(fit).T
                slope, at0 = np.polyfit(x, y, 1)
                self.line = (float(at0), float(slope))
                log.info("the turn's torque trend: %+.2f N m per deg", np.radians(slope))
            elif abs(tau) > TURN_EARLY:
                return abs(tau), "N m"
            return None
        above = abs(tau - (self.line[0] + self.line[1] * a))
        return (above, "N m above the trend") if above > TURN_TORQUE else None


def _hinge(cell: DoorCell) -> np.ndarray:
    """The hinge's axis (unit, base frame), turning the door open."""
    v = matrix_to_rotvec(door_motion(cell, 1.0)[:3, :3])
    return v / np.linalg.norm(v)


def door_deg(cell: DoorCell, t_shut, t_now) -> float:
    """The door's angle from where the gripper really is: the flange's turn about the hinge
    since it held the shut door (``t_shut``). REAL: counting the moves sent goes wrong (the server
    once said a chunk hadn't started that the arm had run)."""
    r = np.asarray(t_now)[:3, :3] @ np.asarray(t_shut)[:3, :3].T
    return float(np.degrees(matrix_to_rotvec(r) @ _hinge(cell)))


def near_look(cell: DoorCell, disc, t_fc, seed) -> tuple[list[float], bool]:
    """The near look's joints: square to the knob, ``NEAR_SQUARE`` out, if in reach (``True``);
    else slanted as the far look, ``NEAR`` out (``False``)."""
    n, _, up = door_plane(cell)
    try:
        return _solve(look_pose(disc, n, up, NEAR_SQUARE, t_fc), seed, "the near look"), True
    except DoorError:
        return _solve(look_pose(disc, far_view(cell), up, NEAR, t_fc), seed, "the near look"), False


def wrist_first(q) -> list[float]:
    """Home with joint 4 already where ``q`` has it: on the way from home to the far look (joint
    4 turns 257 deg) the forearm passes 1.5 cm from wrist 2 in one joint move, 1.8 via this."""
    return [*HOME[:3], float(q[3]), *HOME[4:]]


def _flange(hw) -> np.ndarray:
    return fk_matrix(hw.joints())


def arc(cell: DoorCell, t_shut, a0: float, a1: float, seed, out_of=None,
        every: float = SWING_STEP, joint_step: float = JOINT_STEP,
        t_from=None) -> tuple[list, list]:  # fmt: skip
    """Joints along the door's arc from ``a0`` to ``a1`` deg, holding the knob where the flange
    was at ``t_shut`` (the door shut): a waypoint every ``SWING_STEP``, more where the joints
    would move more than ``JOINT_STEP`` between two (near the wrist's singularity, ~42 deg, the
    wrist turns fast: in between, the gripper would leave the arc and strain the grip).
    ``out_of(deg)``: a move (m, base frame) added there (the knob pulled out along its radius).
    ``a1`` under ``a0``: the arc back towards shut. ``t_from`` (``--bug-fixes``): the flange
    where it is at ``a0``: the arc starts there (no jump onto the planned one: 14.12., 86 N when
    the first waypoint was 4.4 mm off), and the gap to the planned arc (position and turn) is
    taken up evenly over the chunk. Returns the joints and the door's angle at each."""
    out, angles, q, a = [], [], list(seed), a0
    sign = 1.0 if a1 >= a0 else -1.0

    def planned(deg: float) -> np.ndarray:
        t = door_motion(cell, deg) @ t_shut
        if out_of is not None:
            t[:3, 3] += out_of(deg)
        return t

    pose = planned
    if t_from is not None:
        t_from, t_a0 = np.asarray(t_from, float), planned(a0)
        gap = t_from[:3, 3] - t_a0[:3, 3]  # the gripper off the planned arc: mm, and a little turn
        twist = matrix_to_rotvec(t_from[:3, :3] @ t_a0[:3, :3].T)

        def pose(deg: float) -> np.ndarray:
            t, turn = planned(deg), door_motion(cell, deg - a0)[:3, :3]
            left = 1.0 - (deg - a0) / (a1 - a0) if a1 != a0 else 0.0  # the gap still to take up
            t[:3, 3] += left * (turn @ gap)
            t[:3, :3] = rotvec_to_matrix(left * (turn @ twist)) @ t[:3, :3]
            return t

    while sign * (a1 - a) > 1e-6:
        step = sign * min(every, sign * (a1 - a))
        while True:
            nxt = _solve(pose(a + step), q, "opening the door")
            jump = float(np.abs(np.subtract(nxt, q)).max())
            if jump <= joint_step or abs(step) < 0.02:
                break
            step /= 2
        if jump > 0.35:
            raise DoorError(f"opening the door: the arm would flip at {a + step:.1f} deg")
        out.append(q := nxt)
        a += step
        angles.append(a)
    return out, angles


class HingeFit:
    """
    Where the hinge really is, learnt from the force on the knob as the door opens: a shift of
    the ICP hinge in the plane square to its axis. ``add`` takes the door's angle and the force
    change since the door was shut (base frame, on the tool: ``tcp_force``), at the end of a
    chunk planned about ``cell()``; ``cell()`` is then the cell with the hinge moved.

    The planned arc about a hinge ``d`` off the true one runs ``g.d`` outside the door's, with
    ``g = u(a) - u0``; the door pushes the knob back in: radial force ``f_r = -k g.d``. So each
    chunk gives one equation ``g.d_true = g.d_used + f_r / k``; all of them, a least squares fit
    held to the ICP hinge (weighed by ``HINGE_SIGMA`` against ``FORCE_SIGMA / k``). Near shut
    ``g`` ~ 0: the first chunks count little. ``k``: ``stiffness``, measured (``probe``).
    """

    def __init__(self, cell: DoorCell, knob0) -> None:
        self.ref, self.knob0 = cell, np.asarray(knob0, float)
        self.axis = _hinge(cell)
        e1 = np.cross(self.axis, [0.0, 0.0, 1.0] if abs(self.axis[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        self.basis = np.c_[e1, np.cross(self.axis, e1)]  # 3x2: the plane square to the axis
        self.stiffness: float | None = None  # N/m
        self.obs: list[tuple[np.ndarray, float, float]] = []  # (g, g.shift used, f_r)
        self.shift = np.zeros(2)  # m, in ``basis``
        self.seen: list[tuple[float, float]] = []  # (deg, radial N) per chunk
        self.drift: Drift | None = None  # the estimate's own change, taken out (``Drift``)
        self.base_deg = 0.0  # where the force's baseline was taken (``--bug-fixes``: past shut)

    def corrected(self, deg: float, force_change) -> np.ndarray:
        """``force_change`` (since shut, at ``deg``) less the estimate's drift, if known."""
        f = np.asarray(force_change, float)
        if self.drift is None:
            return f
        return f - (self.drift.change(deg) - self.drift.change(self.base_deg))[: len(f)]

    def offset(self) -> np.ndarray:
        """The hinge's shift from ICP's (base frame, m)."""
        return self.basis @ self.shift

    def cell(self) -> DoorCell:
        t = np.eye(4)
        t[:3, 3] = self.offset()
        return self.ref.moved(t)

    def radial(self, deg: float) -> tuple[np.ndarray, np.ndarray]:
        """``u0`` and ``u(deg)``: hinge -> knob, square to the axis, about the hinge now used."""
        hinge = self.cell().hinge
        r0 = self.knob0 - hinge
        r0 -= (r0 @ self.axis) * self.axis
        u0 = r0 / np.linalg.norm(r0)
        return u0, rotvec_to_matrix(self.axis * np.radians(deg)) @ u0

    def pull(self) -> float:
        """How far (m) out along ``u`` the arc is aimed past the fitted door's, for ``PULL``."""
        return 0.0 if self.stiffness is None else PULL / self.stiffness

    def add(self, deg: float, force_change, out: float = 0.0, at=None) -> float:
        """A chunk's end: the door at ``deg``, the force change since shut, the arm ``out`` (m)
        out along ``u`` past the arc about the hinge used (``pull``). ``at`` (``--bug-fixes``:
        the arc starts where the gripper is, not on the planned one): where the knob is held
        (base frame); how far the arm is off ICP's arc is then measured, not assumed. Refits if
        the stiffness is known. Returns the radial force (N, on the tool, + outwards: pressing
        the knob in)."""
        u0, u = self.radial(deg)
        f_r = float(self.corrected(deg, force_change)[:3] @ u)
        g = self.basis.T @ (u - u0)
        if at is None:
            used = float(g @ self.shift) + out
        else:  # off ICP's arc along u: (I - R) d + out for an arc about a hinge d off
            on_icp = door_motion(self.ref, deg)[:3, :3] @ (self.knob0 - self.ref.hinge)
            used = float((np.asarray(at, float) - self.ref.hinge - on_icp) @ u)
        self.obs.append((g, used, f_r))
        self.seen.append((round(deg, 1), round(f_r, 1)))
        self.fit()
        return f_r

    def fit(self) -> None:
        if self.stiffness is None or not self.obs:
            return
        c = 1.0 / self.stiffness  # m/N
        a = (c * FORCE_SIGMA / HINGE_SIGMA) ** 2 * np.eye(2)
        b = np.zeros(2)
        for g, used, f_r in self.obs:
            a += np.outer(g, g)
            b += g * (used + c * f_r)  # g.d_true = g.d_used + out - off_arc, off_arc = -c f_r
        self.shift = np.linalg.solve(a, b)
        if np.linalg.norm(self.shift) > HINGE_MAX:
            off, most = 1000 * np.linalg.norm(self.shift), 1000 * HINGE_MAX
            raise DoorError(f"opening the door: the force puts the hinge {off:.0f} mm from "
                            f"where ICP has it, over {most:.0f}: is its pose wrong?")  # fmt: skip


class Pressing:
    """
    ``_watched``'s check while the door opens: the radial force (on the tool, + outwards: the
    knob pressed into the door, ``KNOB_SLIDE``) since the door was shut, at the door's angle from
    the arm's joints; a stop over ``PUSH_STOP`` in two looks in a row (one: noise, REAL +-4 N).
    ``base``: the force at the chunk's start - the shut one (``_watched`` gives the change from
    the chunk's start). ``watch``: ``open_by_knob``'s, given each look's angle and the force
    holding the door back (N, since shut, against the knob's way as the door opens).
    """

    def __init__(self, cell: DoorCell, t_shut, fit: HingeFit, base, watch=None) -> None:
        self.cell, self.t_shut, self.axis, self.fit = cell, np.asarray(t_shut, float), fit.axis, fit
        self.u0 = fit.radial(0.0)[0]
        self.base = np.asarray(base, float)[:3]
        self.peak, self.over = -np.inf, 0
        self.watch = watch

    def __call__(self, state: dict, df) -> tuple[float, str] | None:
        a = door_deg(self.cell, self.t_shut, fk_matrix(state["joints"]))
        u = rotvec_to_matrix(self.axis * np.radians(a)) @ self.u0
        f = self.fit.corrected(a, np.asarray(df[:3], float) + self.base)[:3]
        f_r = float(f @ u)
        if self.watch is not None:
            self.watch.sample(a, -float(f @ np.cross(self.axis, u)))
        self.peak = max(self.peak, f_r)
        self.over = self.over + 1 if f_r > PUSH_STOP else 0
        return (f_r, "N pressing the knob in") if self.over >= 2 else None


def ease_out(hw, fit: HingeFit, deg: float, f_r: float, speed: float) -> float:
    """After a ``Pressing`` stop: the knob drawn back out along ``u`` till the arm pulls it
    ``PULL``: ``(f_r + PULL) / stiffness`` (before the probe: 10 N/mm), watched. Returns how
    far (m)."""
    k = fit.stiffness or 1e4
    move = float(np.clip((f_r + PULL) / k, 0.0002, 0.003))
    t = _flange(hw)
    t[:3, 3] += move * fit.radial(deg)[1]
    _watched(hw, _chain([t], hw.joints(), "easing the knob out"), speed, "easing the knob out",
             FORCE_LIMIT)  # fmt: skip
    return move


class Drift:
    """The force estimate against the door's angle, measured in free air (``measure_drift``):
    ``change(deg)``, the 6-vector the estimate moves from shut to ``deg`` with no force on the
    tool, to take out of what the door's correction reads. Both ways averaged."""

    def __init__(self, samples) -> None:
        by: dict[float, list] = {}
        for s in samples:
            by.setdefault(round(float(s["deg"]), 1), []).append(np.asarray(s["force"], float))
        self.deg = np.array(sorted(by))
        self.force = np.array([np.mean(by[d], axis=0) for d in self.deg])

    @classmethod
    def load(cls, path) -> Drift:
        return cls(json.loads(Path(path).read_text())["samples"])

    def change(self, deg: float) -> np.ndarray:
        at = [np.interp(deg, self.deg, self.force[:, i]) for i in range(self.force.shape[1])]
        return np.asarray(at) - self.force[int(np.argmin(np.abs(self.deg)))]


def drift_arc(cell: DoorCell, t_shut, end_deg: float, seed) -> tuple[list, list]:
    """The door's arc from ``end_deg`` back to shut, ``DRIFT_BACK`` back along the gripper's
    axis (``arc``, solved from ``seed``: the arm there after letting go), as far as it reaches.
    Returns the joints and the door's angle at each, from the lowest up to ``end_deg``."""
    z = np.asarray(t_shut, float)[:3, 2]

    def back(deg: float) -> np.ndarray:
        return -DRIFT_BACK * (door_motion(cell, deg)[:3, :3] @ z)

    t_end = door_motion(cell, end_deg) @ np.asarray(t_shut, float)
    t_end[:3, 3] += back(end_deg)
    joints, angles = [_solve(t_end, seed, "the drift sweep")], [end_deg]
    while angles[-1] > 1e-6:  # a step at a time: it ends where the arm can't reach (near shut)
        try:
            q, a = arc(cell, t_shut, angles[-1], max(angles[-1] - DRIFT_STEP, 0.0), joints[-1],
                       back, DRIFT_EVERY, np.radians(10.0))  # fmt: skip
        except DoorError as err:
            log.warning("the drift sweep stops at %.1f deg: %s", angles[-1], err)
            break
        joints += q
        angles += a
    return joints[::-1], angles[::-1]


def measure_drift(hw, cell: DoorCell, t_shut, end_deg: float, speed: float) -> list[dict]:
    """From where the arm let go at ``end_deg`` (``DRIFT_BACK`` out), the arc back to shut and up
    again, holding nothing, still every ``DRIFT_STEP``: the force there (``_force_now``, 10
    looks). Watched: over ``DRIFT_LIMIT`` it stops (it met something). Ends where it began."""
    joints, angles = drift_arc(cell, t_shut, end_deg, hw.joints())
    stops = sorted({int(np.argmin(np.abs(np.asarray(angles) - d)))
                    for d in [*np.arange(0.0, end_deg, DRIFT_STEP), end_deg]})  # fmt: skip
    samples: list[dict] = []

    def sample(i: int, way: str) -> None:
        _still(hw, 0.5)
        f = _force_now(hw, 10)
        if f is None:
            raise DoorError("measuring the drift: no tcp_force from the server")
        samples.append({"deg": round(float(angles[i]), 2), "way": way, "force": f.tolist()})
        log.info("drift %-4s %5.1f deg: force %s N", way, angles[i], np.round(f[:3], 1))

    now = stops[-1]
    _watched(hw, [joints[now]], speed, "the drift sweep", DRIFT_LIMIT)  # onto the arc
    sample(now, "down")
    for i in stops[-2::-1]:
        _watched(hw, joints[i:now][::-1], speed, "the drift sweep", DRIFT_LIMIT)
        now = i
        sample(i, "down")
    for i in stops[1:]:
        _watched(hw, joints[now + 1 : i + 1], speed, "the drift sweep", DRIFT_LIMIT)
        now = i
        sample(i, "up")
    return samples


def probe(hw, fit: HingeFit, deg: float, speed: float) -> float:
    """
    The door's stiffness along ``u`` (hinge -> knob) at ``deg``, holding the knob: the force read
    still where it is and with the knob moved ``PROBE`` out (never in: ``KNOB_SLIDE``), doubled up
    to ``PROBE_MAX`` until it changes by ``PROBE_FORCE``, then back. Sets ``fit.stiffness``;
    returns it (N/m).
    """
    u = fit.radial(deg)[1]
    t0, q0 = _flange(hw), hw.joints()
    f = _force_now(hw)
    here = None if f is None else float(f[:3] @ u)
    step = PROBE
    while True:
        t = t0.copy()
        t[:3, 3] += step * u
        _watched(hw, _chain([t], q0, "probing the door"), speed, "probing the door", FORCE_LIMIT)
        f = _force_now(hw)
        got = [None if f is None else float(f[:3] @ u), here]
        _watched(hw, [q0], speed, "probing the door", FORCE_LIMIT)
        if None in got:
            raise DoorError("probing the door: no tcp_force from the server")
        change = got[1] - got[0]  # out: the door pulls the tool in (-)
        log.info("probe out %.1f mm: radial %s N (out, here)", step * 1000, np.round(got, 1))
        if change >= PROBE_FORCE or step * 2 > PROBE_MAX:
            break
        step *= 2
    k = float(np.clip(change / step, *STIFF))
    log.info("the door's stiffness along the knob's radius: %.0f N/mm (%.1f N over %.1f mm)",
             k / 1000, change, step * 1000)  # fmt: skip
    fit.stiffness = k
    fit.fit()
    return k


def _force_now(hw, n: int = 5) -> np.ndarray | None:
    """``tcp_force`` averaged over ``n`` looks, the arm still."""
    got = []
    for _ in range(n):
        f = _force(hw)
        if f is not None:
            got.append(f)
        time.sleep(POLL)
    return np.mean(got, axis=0) if got else None


def touch(hw, disc, speed: float, closed: bool = True, over: float = TOUCH_OVER) -> float | None:
    """
    From in front of the knob (the gripper square to it): in along the gripper's axis until the
    fingers meet something, back off till they just leave it. Returns how far past ``disc``
    they met it (m, + deeper along the gripper's axis); the arm back where it started.
    ``closed``: the fingers closed, on the disc's face (centred within 7.5 mm, or on the bar's
    rounded edge and turning the knob: ``grasp`` checks first, with them open); nothing met
    within ``over``: ``DoorError``. Open (as wide as they go): a finger on the bar's front
    (the knob 7.5 to 37 mm off sideways), or the door's edge, astride the bar (~20 mm deeper:
    the knob nearer than the plane has it; ``grasp`` tells them apart), or ``None``: nothing in
    their way. The fingers open
    after. (Where the knob is sideways isn't told by the torque: the lever is a few mm, the
    torque some 0.1 N m, under what the robot measures well.)
    """
    q_pre = hw.joints()
    t = _flange(hw)
    z = t[:3, 2]  # the gripper's axis, into the knob
    tip = t[:3, 3] + TIPS * z
    s0 = float((np.asarray(disc) - tip) @ z)  # the fingertips -> the face, as thought
    what = "the fingers closed" if closed else "the fingers open"

    def at(s: float) -> np.ndarray:  # the flange with the tips ``s`` further in
        out = t.copy()
        out[:3, 3] += s * z
        return out

    _check(hw.gripper("close" if closed else "open"), what)
    _path(hw, _chain(line(t, at(s0 - TOUCH_SHORT)), q_pre, "to the knob"), speed * 5, "to the knob")
    q_near = hw.joints()
    f0 = _force_now(hw)
    if f0 is None:
        raise DoorError("touching the knob: no tcp_force from the server")
    slow_in = _chain(line(at(s0 - TOUCH_SHORT), at(s0 + over), 0.001), q_near, "to touch")
    try:
        _watched(hw, slow_in, TOUCH_SPEED, f"touching the knob, {what}", TOUCH_FORCE, f0=f0)
        met = False
    except ForceStopError:
        met = True
    if not met:
        _path(hw, [q_near, q_pre], speed, "back from the knob")
        _check(hw.gripper("open"), "gripper open")
        if not closed:
            log.info("touching, the fingers open: nothing in their way %.0f mm past the face",
                     1000 * over)  # fmt: skip
            return None
        raise DoorError(f"touching the knob: nothing within {1000 * over:.0f} mm past where "
                        f"the disc's face should be: the plane (ICP) is that far off?")  # fmt: skip
    now = _flange(hw)  # off, till it lets go
    off = now.copy()
    off[:3, 3] -= (TOUCH_SHORT + over) * z
    back = _chain(line(now, off, 0.001), hw.joints(), "backing off")

    def let_go(state, df):
        released = float(np.linalg.norm(df[:3]))
        return (released, "N: it let go") if released < TOUCH_SEEN else None

    try:
        _watched(hw, back, TOUCH_BACK_SPEED, "backing off", np.inf, f0=f0, check=let_go)
    except ForceStopError:
        pass
    face = float((_flange(hw)[:3, 3] + TIPS * z - tip) @ z) - s0
    _path(hw, _chain(line(_flange(hw), t), hw.joints(), "back from the knob"), speed,
          "back from the knob")  # fmt: skip
    _check(hw.gripper("open"), "gripper open")
    log.info("touched, %s, %+.1f mm from where the disc's face was thought", what, 1000 * face)
    return face


def _see(hw, cell: DoorCell, guess, viz=None, seen=None) -> Look:
    frame = hw.rgbd()
    got, why = detect(frame, cell, guess)
    if seen is not None:
        seen(frame, guess, got, why)
    if got is None:
        raise DoorError(why)
    if viz is not None and viz.on:
        from team_solution.cabinet import flange_cam as hand_eye

        viz.camera(frame, hand_eye(frame))
    log.info("knob at %s mm (%.0f mm from the guess), seen from %.2f m, %.0f deg off square; "
             "disc %.1f px", np.round(got.disc * 1000), 1000 * np.linalg.norm(got.disc - guess),
             got.distance, got.view_deg, got.px[2])  # fmt: skip
    return got


def _in(hw, p: Plan, disc, speed: float) -> None:
    """``p``'s way in, watched: fast to ``GRASP_SHORT`` short of the disc's face, then slow
    (a finger meeting the bar stops before it presses hard)."""
    if p.how != "along its axis":  # up along the bar: the fingers astride it all the way
        _watched(hw, p.approach, speed, "up onto the knob", GRASP_FORCE)
        return
    t_pre, t_grip = fk_matrix(p.pre), fk_matrix(p.approach[-1])
    z = t_pre[:3, 2]
    t_near = t_pre.copy()
    t_near[:3, 3] += ((np.asarray(disc) - t_pre[:3, 3] - TIPS * z) @ z - GRASP_SHORT) * z
    a = _watched(hw, _chain(line(t_pre, t_near), p.pre, "in to the knob"), speed,
                 "in to the knob", GRASP_FORCE)  # fmt: skip
    b = _watched(hw, _chain(line(t_near, t_grip, 0.001), hw.joints(), "in to the knob"),
                 TOUCH_SPEED, "onto the bar", GRASP_FORCE)  # fmt: skip
    log.info("in to the knob: the force changed by %.1f N at most, the last %.0f mm %.1f N", a,
             1000 * GRASP_SHORT, b)  # fmt: skip


def in_reach(cell: DoorCell, disc, along, end_deg: float = MAX_OPEN) -> tuple[Plan, float]:
    """The plan for the knob at ``disc``, or where there is none (the way in, or anywhere to
    ``end_deg``, out of reach), the first of ``SHIFTS`` beside it (across the bar) along its
    axis, and how far beside (m). The look may be that far off sideways (``grasp`` finds the
    knob from there, and the door is planned again as it opens)."""
    try:  # in reach (along its axis, or else up the bar from below): from there
        return plan(cell, disc, along, end_deg=end_deg), 0.0
    except DoorError as err:
        why = err
    a = np.asarray(along, float)
    x = ROLL * np.cross(a, way_in(cell, a, APPROACH))  # the fingers close along it
    x /= np.linalg.norm(x)
    for shift in SHIFTS[1:]:  # the whole task, from beside: the way off the door, too
        try:
            q = plan(cell, np.asarray(disc) + shift * x, along, end_deg=end_deg)
        except DoorError as err:
            log.info("%+.0f mm beside: %s", 1000 * shift, err)
            continue
        if q.how == "along its axis":
            log.info("out of reach where the look has it (%s); %+.0f mm beside isn't", why,
                     1000 * shift)  # fmt: skip
            return q, shift
    raise why


class NoGripError(DoorError):
    """Closed on the knob, the gap read isn't the bar's: the fingers open, the arm out in front."""


def grasp(hw, cell: DoorCell, disc, along, p: Plan, speed: float, out: dict | None = None,
          start: float = 0.0) -> np.ndarray:  # fmt: skip
    """
    From ``p.pre`` (in front of the knob): in and grip the bar, centred across it whatever a
    look's error sideways (the fingers close across it). Along the knob's axis, first a touch
    with the fingers open, on to where the lock's plate should be: a finger on the bar's front
    (the knob 7.5 to 37 mm off), out and again ``SEARCH`` beside it, one side then the other,
    then twice as far; the bar between them, their tips meet the plate, and the disc's face is
    ``FACE_ABOVE_PLATE`` in front of it (the knob itself never pressed: it slides in). No plate
    met, or no grip on the bar after it: a touch with them closed (on the disc, near the middle)
    gives the depth. In (watched), close; off-centre (the gap read wider than the bar's): open,
    move sideways by half the excess, towards the side the force pushed the tool, and close
    again. ``p`` is planned for ``start`` beside the disc (``in_reach``), the arm at ``p.pre``.
    Returns the disc where the grip found it (base frame); ``DoorError`` when no grip.
    """
    out = {} if out is None else out
    disc = np.asarray(disc, float)
    x = fk_matrix(p.pre)[:3, 0]  # the fingers close along it: sideways across the bar
    shift, z = start, fk_matrix(p.pre)[:3, 2]
    if p.how != "along its axis":
        log.warning("the knob's depth and side not touched (the way in is %s)", p.how)
        _in(hw, p, disc + shift * x, speed)
        return _close(hw, p, disc, shift, x, speed, out)
    if not TOUCH:  # robot.yaml knob.touch false: the look's depth, moved DEPTH_OFFSET
        disc = disc + DEPTH_OFFSET * z
        log.info("no touch (knob.touch false): straight in, the disc %+.1f mm along the way in",
                 1000 * DEPTH_OFFSET)  # fmt: skip
        out["depth_by"], out["touch_mm"] = "look", round(1000 * DEPTH_OFFSET, 1)
        p = plan(cell, disc + shift * x, along, whole=False)
        _path(hw, [hw.joints(), p.pre], speed, "in front of the knob")
        _in(hw, p, disc + shift * x, speed)
        return _close(hw, p, disc, shift, x, speed, out)
    blocked: dict[float, float] = {}  # shift -> how deep an open finger met something
    plate = None  # how deep the open fingers met the plate, past where the disc's face is thought
    for shift in (start, *(v for v in SHIFTS if v != start)):
        if shift != start:
            try:
                p = plan(cell, disc + shift * x, along, whole=False)
            except DoorError as err:
                log.info("%+.0f mm beside: %s", 1000 * shift, err)
                continue
            if p.how != "along its axis":
                log.info("%+.0f mm beside: out of reach along its axis", 1000 * shift)
                continue
            log.info("trying %+.0f mm beside", 1000 * shift)
            _path(hw, [hw.joints(), p.pre], speed, "beside the knob")
        hit = touch(hw, disc + shift * x, speed, closed=False, over=FACE_ABOVE_PLATE + PLATE_OVER)
        if hit is None:  # the bar between them, the plate further than thought
            break
        if hit > FACE_ABOVE_PLATE - PLATE_TOL:  # the bar between them, the tips on the plate
            plate = hit
            break
        log.info("the fingers open met something %+.0f mm beside, %+.1f mm deep", 1000 * shift,
                 1000 * hit)  # fmt: skip
        blocked[shift] = hit
        deep = max(blocked, key=blocked.get)
        if blocked[deep] - min(blocked.values()) > EDGE_DEEPER:  # there: the door's edge
            log.info("%+.0f mm beside, that was the door's edge, the bar between the fingers "
                     "(%.0f mm deeper than the bar's front)", 1000 * deep,
                     1000 * (blocked[deep] - min(blocked.values())))  # fmt: skip
            shift = deep
            p = plan(cell, disc + shift * x, along, whole=False)
            _path(hw, [hw.joints(), p.pre], speed, "in front of the knob")
            break
    else:
        raise DoorError(f"in to the knob: a finger on the bar within {2000 * SEARCH:.0f} mm "
                        f"either side of where the look has it: is it there?")  # fmt: skip

    def by_touch(disc):  # the closed fingers on the disc: within 7.5 mm of the middle
        depth = touch(hw, disc + shift * x, speed)
        out["depth_by"] = "touch"
        out["touch_mm"] = round(1000 * (float((disc - seen) @ z) + depth), 1)  # from the look's
        return disc + depth * z

    seen = disc
    if plate is None:
        log.info("the open fingers met no plate %.0f mm past the face: the closed fingers touch "
                 "the disc", 1000 * (FACE_ABOVE_PLATE + PLATE_OVER))  # fmt: skip
        disc = by_touch(disc)
    else:
        depth = plate - FACE_ABOVE_PLATE
        log.info("the open fingers met the plate %+.1f mm from where it should be: the disc's "
                 "face there", 1000 * depth)  # fmt: skip
        out["depth_by"], out["touch_mm"] = "plate", round(1000 * depth, 1)
        disc = disc + depth * z
    for last_try in (plate is None, True):
        p = plan(cell, disc + shift * x, along, whole=False)
        _path(hw, [hw.joints(), p.pre], speed, "in front of the knob")
        _in(hw, p, disc + shift * x, speed)
        try:
            return _close(hw, p, disc, shift, x, speed, out)
        except NoGripError as err:
            if last_try:
                raise
            log.warning("%s: the closed fingers touch the disc", err)
            disc = by_touch(disc)
    raise AssertionError("unreachable")


def _close(hw, p: Plan, disc, shift: float, x, speed: float, out: dict) -> np.ndarray:
    """In on the bar (``p``'s grip): close, centred across it (``grasp``)."""
    reading_from(hw)
    want = reading_mm()
    last = None  # (the gap read, the side moved) the close before
    for tries in range(CENTRE_TRIES + 1):
        f0 = _force_now(hw, 3)
        g = _check(hw.gripper("close", force_n=GRIP_FORCE), "grip")
        width = g.get("width_mm")
        out["grip_mm"] = width
        if not holding(g) or width < want - GRIP_TOL_MM:
            _check(hw.gripper("open"), "gripper open")
            _path(hw, _chain(line(_flange(hw), fk_matrix(p.pre)), hw.joints(), "out"), speed,
                  "out of the knob")  # fmt: skip
            raise NoGripError(f"no grip on the bar: {width} mm read, {want:.1f} expected "
                              f"({grip_mm():.1f} real + {READING_MM:g} added)")  # fmt: skip
        off = (width - want) / 2000  # m, either side
        if width - want <= GRIP_TOL_MM:
            break
        f1 = _force_now(hw, 3)
        push = None if f0 is None or f1 is None else float((f1 - f0)[:3] @ x)
        if push is not None and abs(push) > SIDE_FORCE:  # the tool pushed towards the bar
            side, why = float(np.sign(push)), f"the force {push:+.0f} N"
        elif last is not None:  # wider than before: the wrong way
            side = last[1] if width < last[0] else -last[1]
            why = "the gap against the last"
        else:
            side, why = 1.0, "a guess"
        log.info("gripped %.1f mm off-centre (%.1f mm read, %.1f expected): %+.0f, by %s",
                 1000 * off, width, want, side, why)  # fmt: skip
        if tries == CENTRE_TRIES:
            _check(hw.gripper("open"), "gripper open")
            raise DoorError(f"the grip still {1000 * off:.1f} mm off-centre after {tries} moves")
        last = (width, side)
        _check(hw.gripper("open"), "gripper open")
        t = _flange(hw)
        to = t.copy()
        to[:3, 3] += side * off * x
        _path(hw, _chain(line(t, to, 0.002), hw.joints(), "sideways"), speed, "centring on the bar")
        shift += side * off
    out["grip_shift_mm"] = round(1000 * shift, 1)
    log.info("gripped: %.1f mm read, %.1f mm real, %+.1f mm sideways of the look", width,
             width - READING_MM, 1000 * shift)  # fmt: skip
    return np.asarray(disc, float) + shift * x


def open_by_knob(hw, cell: DoorCell, *, cabinet=None, planner: Planner | None = None,
                 confirm=None, scale: float = 1.0, end_deg: float = MAX_OPEN,
                 viz=None, seen=None, adapt: bool = True, drift: Drift | None = None,
                 measure: bool = False, found: Look | None = None,
                 relook: bool = False, back_deg: float | None = None,
                 watch=None, fitted=None, bug_fixes: bool = False) -> dict:  # fmt: skip
    """
    Run it on ``hw`` (``HardwareClient``, or anything with its methods). ``cell``: the CAD's
    poses; ``cabinet`` (4x4): where the cabinet really is, if known (the door's plane comes from
    it). ``planner``: plans the free moves around the cell (MoveIt); the contact moves are this
    module's lines and arcs either way. ``confirm(step)``: called before each step, may raise to
    stop. ``seen(frame, guess, look, why)``: called with each look's frame and what was found in
    it (``look`` ``None``: nothing, ``why``), e.g. to show it (``annotate``). ``scale``: speed
    factor (new motions: 0.1, then 0.5, then 1). ``adapt``: correct the hinge from the force as
    the door opens (``HingeFit``). ``drift``: the force estimate's drift with the pose
    (``Drift``), taken out of what the correction reads. ``measure``: after letting go, sweep the
    arc in free air and measure it (``measure_drift``: ``out["drift"]``). ``found``: the knob
    already seen (``knob_workflow``'s square looks), the arm still there: no home, no far or near
    look, straight in front of it (``relook``: the near look first, from there). ``back_deg``:
    once open to ``end_deg``, the door back to this angle before letting go, holding the knob,
    stopped by a force rise (``BACK_FORCE``: it rests on something, e.g. the latch on the table;
    ``latch_workflow``). ``watch``: while the door opens, given every force look
    (``sample(deg, newtons)``: the force holding the door back), it may shorten the chunks
    (``limit(deg, next_deg)``) and end the opening before ``end_deg`` (``done(deg)``);
    ``report()`` goes to ``out["watch"]`` (``latch_workflow.LatchFeel``). ``fitted(cell, deg,
    end_deg)``: after each chunk of the opening, the cell with the hinge where the force puts it
    and the door's angle (to show it: ``knob_workflow.Show.hinge_fit``). ``bug_fixes``
    (``--bug-fixes``, 14.12.'s): the force's baseline taken again after the first chunk (the
    latch let go: not with the knob held at its end stop), and each chunk from where the gripper
    is (``arc``'s ``t_from``). Returns what it
    saw and did: the two looks, the grip width, the door's angle, the force, the hinge's
    correction.
    """
    if not 0 < scale <= 1:
        raise DoorError(f"speed scale {scale} must be in (0, 1]")
    confirm = confirm or (lambda step: None)
    log.info("the gripper reads the gap + %.1f mm (its range %s mm)", reading_from(hw),
             hw.gripper_state().get("external_range_mm"))  # fmt: skip
    fast = SPEED * scale
    ref = cell
    if cabinet is not None:
        cell = ref.moved(np.asarray(cabinet, float))
    if planner is not None:
        planner.place(ref, None if cabinet is None else np.asarray(cabinet, float))
    if viz is not None and viz.on:
        viz.follow(hw)
    out: dict = {}
    _, _, up = door_plane(cell)

    if found is not None:
        near = _found(hw, cell, found, relook, planner, fast, confirm, viz, seen)
        out["near"], out["looks_apart_mm"] = near.disc.tolist(), None
    else:
        near = _looks(hw, cell, out, planner, fast, confirm, viz, seen)
    out["bar_deg_off_up"] = round(float(np.degrees(np.arccos(near.along @ up))), 1)
    return _grip_and_open(hw, cell, near, out, planner=planner, confirm=confirm, scale=scale,
                          end_deg=end_deg, adapt=adapt, drift=drift, measure=measure,
                          back_deg=back_deg, watch=watch, fitted=fitted,
                          bug_fixes=bug_fixes)  # fmt: skip


def _found(hw, cell, found: Look, relook: bool, planner, fast: float, confirm, viz,
           seen) -> Look:  # fmt: skip
    """``open_by_knob``'s start when the knob is already seen: the gripper open, and if
    ``relook``, the near look from where the arm is."""
    _check(hw.gripper("open"), "gripper open")
    if not relook:
        return found
    q_near, square = near_look(cell, found.disc, _hand_eye(hw), hw.joints())
    confirm(f"to the near look ({'square' if square else 'slanted'})")
    _go(hw, planner, q_near, 0.0, fast, "near look")
    near = _see(hw, cell, found.disc, viz, seen)
    jump = float(np.linalg.norm(near.disc - found.disc))
    log.info("the near look %.1f mm from the knob found", jump * 1000)
    if jump > AGREE:
        raise DoorError(f"the near look is {jump * 1000:.0f} mm from the knob found: a wrong "
                        f"detection?")  # fmt: skip
    return near


def _looks(hw, cell, out: dict, planner, fast: float, confirm, viz, seen) -> Look:
    """``open_by_knob``'s start: home, the far look at the CAD's knob, the near look at what
    it found; the near one (``out``: both)."""
    n, _, up = door_plane(cell)
    confirm("home, gripper open")
    _go(hw, planner, HOME, 0.0, fast, "home")
    _check(hw.gripper("open"), "gripper open")

    # 1. far look: where the CAD has the knob
    guess = nominal_disc(cell)
    t_fc = _hand_eye(hw)
    q_far = _solve(look_pose(guess, far_view(cell), up, FAR, t_fc), FAR_SEED, "the far look")
    confirm("to the far look")
    if planner is None:  # a joint move: the wrist turned first, at home (clear of the arm)
        _path(hw, [wrist_first(q_far), q_far], fast, "far look")
    else:
        _go(hw, planner, q_far, 0.0, fast, "far look")
    far = _see(hw, cell, guess, viz, seen)
    out["far"] = far.disc.tolist()

    # 2. near look: closer, in front of what the far look found, slanted as the far one
    q_near, square = near_look(cell, far.disc, t_fc, q_far)
    log.info("near look: %s", "square, %g cm" % (NEAR_SQUARE * 100) if square else
             "slanted, %g cm (square is out of reach)" % (NEAR * 100))  # fmt: skip
    confirm("to the near look")
    _go(hw, planner, q_near, 0.0, fast, "near look")
    near = _see(hw, cell, far.disc, viz, seen)
    jump = float(np.linalg.norm(near.disc - far.disc))
    if jump > AGREE:
        log.warning("near and far looks %.1f mm apart: looking again", jump * 1000)
        again = _see(hw, cell, near.disc, viz, seen)
        if np.linalg.norm(again.disc - near.disc) > AGREE / 2:
            raise DoorError("the knob doesn't stay put between looks: a wrong detection?")
        near = again
    out["near"], out["looks_apart_mm"] = near.disc.tolist(), round(jump * 1000, 1)
    return near


def _shown(fitted, *args) -> None:
    """``fitted(*args)`` (a viewer) if given: its errors logged, never stopping the arm."""
    if fitted is None:
        return
    try:
        fitted(*args)
    except Exception as err:  # noqa: BLE001 (showing must not stop the door, held)
        log.warning("showing the hinge fit: %s", err)


def _grip_and_open(hw, cell: DoorCell, near: Look, out: dict, *, planner, confirm, scale: float,
                   end_deg: float, adapt: bool, drift, measure: bool,
                   back_deg: float | None = None, watch=None, fitted=None,
                   bug_fixes: bool = False) -> dict:  # fmt: skip
    """``open_by_knob`` from the knob seen (``near``): grip, turn, open, let go, home."""
    fast, slow = SPEED * scale, SLOW * scale
    n, _, up = door_plane(cell)

    # 3. in and grip: solved (and the whole task checked) before the fingers touch
    p, start = in_reach(cell, near.disc, near.along, end_deg)
    out["way_in"] = p.how
    log.info("the gripper square to the knob, in %s", p.how)
    confirm("in front of the knob")
    _go(hw, planner, p.pre, 0.0, fast, "in front of the knob")
    confirm(
        f"in to the knob, {p.how}: touch it with the fingers open, then closed, then grip it "
        f"(centred by the gap and the force)"
    )
    disc = grasp(hw, cell, near.disc, near.along, p, slow, out, start)

    # 4. turn it clockwise till it opens: a degree at a time, until its end stop (the force)
    confirm(f"turn the knob up to {np.degrees(TURN):.0f} deg, stopping at its end stop")
    axis = disc - H_FACE * n  # where the grip found it
    t_grip = _flange(hw)
    steps = np.r_[np.arange(TURN_STEP, abs(TURN), TURN_STEP), abs(TURN)] * np.sign(TURN)
    turn = _chain([about(axis, n, s) @ t_grip for s in steps], hw.joints(), "turning the knob")
    try:  # one path, watched as it goes: the force rises at the end stop
        _watched(hw, turn, TURN_SPEED * scale, "turning the knob", TURN_FORCE,
                 check=EndStop(n, t_grip))  # fmt: skip
    except ForceStopError as err:  # at the end stop: back off a little, not to strain the grip
        log.info("the knob's end stop: %s; easing off %.1f deg", err, np.degrees(EASE))
        t = _flange(hw)
        back = about(axis, n, -np.sign(TURN) * EASE) @ t
        _path(hw, _chain([back], hw.joints(), "easing off"),
              TURN_SPEED * scale, "easing off the end stop")  # fmt: skip
    t_shut = _flange(hw)  # holding the knob, the door shut
    turned = float(matrix_to_rotvec(t_shut[:3, :3] @ t_grip[:3, :3].T) @ n)
    out["turned_deg"] = round(float(np.degrees(turned)), 1)
    log.info("turned the knob %.1f deg", np.degrees(turned))
    if turned * np.sign(TURN) < TURN_MIN:
        raise DoorError(f"the knob turned only {np.degrees(turned):.1f} deg: blocked? Holding "
                        f"it: open the gripper by hand")  # fmt: skip
    truth = dt._truth(hw)
    if truth is not None:
        log.info("knob %.1f deg, latched: %s (sim only: the truth)", truth["knob_deg"],
                 truth["locked"])  # fmt: skip
        if truth["locked"]:
            raise DoorError("the latch didn't release (sim only: the truth); holding the knob")

    # 5. pull the door open, holding the knob to the end: it lets go only there. Chunk by chunk,
    # each planned from where the arm is, the door's angle from the gripper's pose
    confirm(f"pull the door open to {end_deg:g} deg, holding the knob")
    held, regripped, a = out["grip_mm"], False, 0.0
    f_shut = _force_now(hw)  # the force holding the shut door: changes are measured from it
    fit = HingeFit(cell, t_shut[:3, 3] + TCP_Z * t_shut[:3, 2])
    fit.drift = drift
    _shown(fitted, fit.cell(), 0.0, end_deg)
    out["force_peaks"], out["pressed_n"], out["eased_mm"] = [], [], []
    stops, rebased = 0, not bug_fixes
    while a < end_deg - SWING_STEP / 2:
        nxt = min(a + (CHUNK_DEG if a > 0 or not adapt else FIRST_DEG), end_deg)
        if watch is not None:
            nxt = watch.limit(a, nxt)
        pull = fit.pull() if adapt else 0.0
        out_of = (lambda deg: pull * fit.radial(deg)[1]) if pull else None
        path, _ = arc(fit.cell() if adapt else cell, t_shut, a, nxt, hw.joints(), out_of,
                      t_from=_flange(hw) if bug_fixes else None)  # fmt: skip
        f0 = _force_now(hw) if f_shut is not None else None
        check = Pressing(cell, t_shut, fit, f0 - f_shut, watch) if f0 is not None else None
        eased = 0.0
        try:
            peak = _watched(hw, path, slow, "opening the door", FORCE_LIMIT, f0, check)
            stops = 0
        except ForceStopError as err:  # the hinge further off than thought: refit, go on
            stops += 1
            if stops > RETRIES or (fit.stiffness is None and check is None):
                raise
            peak = err.change
            if check is not None and check.peak >= PUSH_STOP:  # pressing the knob in: out
                a = door_deg(cell, t_shut, _flange(hw))
                eased = ease_out(hw, fit, a, check.peak, slow)
                out["eased_mm"].append((round(a, 1), round(1000 * eased, 2)))
            elif not adapt or fit.stiffness is None:
                raise
            log.warning("%s: refitting the hinge (%d of %d)%s", err, stops, RETRIES,
                        f", eased the knob out {1000 * eased:.1f} mm" if eased else "")  # fmt: skip
        if check is not None:
            out["pressed_n"].append(round(check.peak, 1))
        out["force_peaks"].append(round(peak, 1))
        a = door_deg(cell, t_shut, _flange(hw))
        if adapt and fit.stiffness is None and f_shut is not None:
            out["stiffness_n_mm"] = round(probe(hw, fit, a, slow) / 1000, 1)
        f = _force_now(hw) if f_shut is not None else None
        if f is not None and not rebased:  # --bug-fixes: the latch has let go, the grip is free
            # The shut reading carried the knob's twist against its end stop (14.12.: ~44 N, along
            # the door's swing and down; gone once the door moved). Taken again, all but the
            # radial strain the arc can have built so far (the hinge HINGE_SIGMA off: what the fit
            # needs; the door's stiffness x how far that puts the knob off the arc by now)
            u0, u = fit.radial(a)
            most = (fit.stiffness or 0.0) * np.linalg.norm(u - u0) * HINGE_SIGMA
            keep = float(np.clip((f - f_shut)[:3] @ u, -most, most))
            new = np.asarray(f, float).copy()
            new[:3] -= keep * u
            log.info("the force's baseline taken again at %.1f deg: %s N from the shut one (the "
                     "knob held at its end stop), radial %+.1f N kept", a,
                     np.round((new - f_shut)[:3], 1), keep)  # fmt: skip
            out["rebased_n"] = np.round((new - f_shut)[:3], 1).tolist()
            f_shut, fit.base_deg, rebased = new, a, True
        radial = ""
        if f is not None:
            if adapt:
                held_at = _flange(hw) @ [0.0, 0.0, TCP_Z, 1.0]
                f_r = fit.add(a, f - f_shut, pull + eased, at=held_at[:3] if bug_fixes else None)
            else:
                f_r = float((f - f_shut)[:3] @ fit.radial(a)[1])
                fit.seen.append((round(a, 1), round(f_r, 1)))
            radial = f", radial {f_r:+.0f} N, hinge moved {np.round(1000 * fit.offset(), 1)} mm"
        _shown(fitted, fit.cell(), a, end_deg)
        g = hw.gripper_state()
        truth = dt._truth(hw)
        log.info("door %.1f deg (from the gripper), force change up to %.0f N%s, grip %s %.1f mm%s",
                 a, peak, radial, holding(g), g.get("width_mm") or 0,
                 f"; {truth['deg']:.1f} deg true (sim only)" if truth else "")  # fmt: skip
        if not holding(g):
            out["open_deg"] = round(a, 1)
            _check(hw.gripper("open"), "gripper open")
            t = _flange(hw)
            away = t.copy()
            away[:3, 3] -= LEAVE * t[:3, 2]
            _path(hw, _chain(line(t, away), hw.joints(), "off the knob"), slow, "off the knob")
            raise DoorError(f"lost the knob at {a:.1f} deg: the door stays there")
        if g["width_mm"] < held - SLIP_MM:
            if regripped:
                log.warning("the knob slips again (%.1f mm): going on, watching", g["width_mm"])
            else:
                log.warning("the knob slips (%.1f mm, gripped at %.1f): squeezing with %d N",
                            g["width_mm"], held, REGRIP_FORCE)  # fmt: skip
                g = _check(hw.gripper("close", force_n=REGRIP_FORCE), "grip again")
                held, regripped = g.get("width_mm") or held, True
        if watch is not None and watch.done(a):
            break
    out["open_deg"] = round(a, 1)
    if watch is not None:
        out["watch"] = watch.report()
    if back_deg is not None and back_deg < a:
        confirm(f"the door back to {back_deg:g} deg, holding the knob, till it rests on something")
        path, _ = arc(fit.cell() if adapt else cell, t_shut, a, back_deg, hw.joints())
        try:
            _watched(hw, path, slow, "the door back", BACK_FORCE, _force_now(hw))
        except ForceStopError as err:
            log.info("the door rests on something: %s", err)
        a = door_deg(cell, t_shut, _flange(hw))
        out["back_deg"] = round(a, 1)
        log.info("the door back at %.1f deg", a)
    out["radial_n"], out["hinge_mm"] = fit.seen, np.round(1000 * fit.offset(), 1).tolist()
    _check(hw.gripper("open"), "let go")
    confirm("straight out of the knob")
    t = _flange(hw)
    away = t.copy()
    away[:3, 3] -= LEAVE * t[:3, 2]  # back along the gripper's axis
    leave = _chain(line(t, away), hw.joints(), "off the knob")
    _path(hw, leave, slow, "off the knob")
    if measure:
        confirm(f"the drift: the arc back to shut and open again in free air, "
                f"{DRIFT_BACK * 100:.0f} cm out, still every {DRIFT_STEP:g} deg")  # fmt: skip
        out["drift"] = measure_drift(hw, fit.cell() if adapt else cell, t_shut, a, fast)
    confirm("home")
    if planner is not None:
        _go(hw, planner, HOME, end_deg, fast, "home")
    else:
        q = leave[-1]
        _path(hw, [[q[0], *dt.FOLD, q[5]], [0.0, *dt.FOLD, 0.0], HOME], fast, "fold in, home")
    truth = dt._truth(hw)
    if truth:
        out["truth"] = truth
        log.info("door (sim only, true): %s", truth)
    return out


def _hand_eye(hw) -> np.ndarray:
    """``T_flange_cam``: a frame's ``extrinsics`` (the server's), else ours (``cabinet``)."""
    from team_solution.cabinet import flange_cam as hand_eye

    return hand_eye(hw.rgbd())


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="team_solution.knob", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080", help="hardware server")
    ap.add_argument("--cell", default=CELL_FILE, help="the CAD's poses (.json)")
    ap.add_argument("--confirm", action="store_true", help="ask before each step")
    ap.add_argument("--scale", type=float, default=1.0, help="speed factor: 0.1, 0.5, then 1")
    ap.add_argument("--open-deg", type=float, default=MAX_OPEN, help="pull the door this far")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="where the cabinet is, if not where the CAD has it")  # fmt: skip
    ap.add_argument("--detector", default="auto", choices=("auto", "net", "opencv"),
                    help="the key cylinder in the image: auto = the centre detector on the "
                         "robot, OpenCV's circle in the sim")  # fmt: skip
    ap.add_argument(
        "--measure-drift",
        metavar="FILE",
        help="after the door: sweep its arc in free air, save the force there (.json)",
    )
    ap.add_argument(
        "--drift",
        metavar="FILE",
        help="take the force estimate's drift (--measure-drift's file) out",
    )
    ap.add_argument("--bug-fixes", action="store_true", help=BUG_FIXES_HELP)
    return ap


def load_cell(args) -> tuple[DoorCell, np.ndarray | None]:
    """The CAD's cell and where the cabinet is (``--cell``, ``--cabinet``)."""
    cell = DoorCell.load(args.cell)
    return cell, dt.cabinet_offset(cell, *args.cabinet) if args.cabinet else None


def main(argv: list[str] | None = None, planner: Planner | None = None, seen=None) -> int:
    """The command line; ``planner``, ``seen``: see ``open_by_knob`` (``team_green_ros``'s
    ``knob_task`` passes MoveIt's, and shows the looks in RViz)."""
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(args.url)
    choose_detector(hw, args.detector)
    cell, cabinet = load_cell(args)
    term = dt.Terminal() if sys.stdin.isatty() and args.confirm else None
    drift = Drift.load(args.drift) if args.drift else None
    try:
        out = open_by_knob(hw, cell, planner=planner, scale=args.scale, end_deg=args.open_deg,
                           cabinet=cabinet, confirm=term.ask if term else None, seen=seen,
                           drift=drift, measure=bool(args.measure_drift),
                           bug_fixes=args.bug_fixes)  # fmt: skip
        if args.measure_drift:
            Path(args.measure_drift).write_text(json.dumps(
                {"samples": out["drift"], "cabinet": args.cabinet, "open_deg": out["open_deg"],
                 "payload_kg": hw.state().get("payload_kg")}, indent=1))  # fmt: skip
            logging.info("the drift: %s", args.measure_drift)
    except (DoorError, HardwareError, ValueError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
