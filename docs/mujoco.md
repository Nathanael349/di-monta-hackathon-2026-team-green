# The cell in MuJoCo

A MuJoCo world of our cell that answers like the **hardware server**. Your code, `make run` and
MoveIt drive it unchanged, at your desk, with no robot. Desk only.

| In the world | Source |
|---|---|
| UR20 | Universal Robots' CAD from ROS's `ur_description`: the textured visual meshes, and the collision meshes for contacts (kinematics match `geometry.fk` to 0.00 mm) |
| table, machine and door (hinge on the left seen from the robot, handle on the right) | the organisers' CAD in `models/`, placed as in `di.monta_Master_Assembly.stl`; contacts use each part's convex hull |
| robot base in the middle of the table's long side, 12.5 cm from the machine-side edge | photo (the robot isn't in the assembly); door mass is a guess |
| Schmalz **ECBPi 12 24V-DC M12-8** on the flange: Ø 76 × 88.6 mm, 775 g, plus a suction cup | [datasheet](https://www.schmalz.com/en/10.03.01.00314); adapter plate and cup are guesses |
| Intel RealSense **D455** on the wrist, placed by our hand-eye calibration, with the colour stream's intrinsics (1280 × 720, fx 647.2, fy 646.3, cx 643.7, cy 369.5) | calibration of 8.12.; `data/hand_eye.json` replaces it if present |

All values, with their sources, are at the top of `mujoco_cell/world.py`. Change what you
measure there. World frame = the controller's Base frame, so poses match `hw.tcp_posture()`.

## Run it

Once:

```bash
make install-sim     # MuJoCo in the venv
make mujoco-model    # the UR20 for MuJoCo (uses the ROS Docker image)
```

Then:

```bash
make mujoco                          # terminal 1: the window + a server on http://localhost:8081
make ros-mujoco                      # terminal 2: RViz + MoveIt, Execute moves the MuJoCo arm
make run URL=http://localhost:8081   # or your task, as on the robot
```

`MUJOCO_ARGS="--door 90"` starts with the door open. `make mujoco-headless` runs without a window.

## The door

The door hangs on its back edge at the cabinet's front frame, as in the CAD, and is latched. The
knob on its lock side turns about its stem: pushing its **top back** towards the cabinet, along
the door's side, by 15° releases the latch, and the latch's spring pushes the door ajar (about
10°, where the hinge friction stops it). Once opened and shut again, it latches. With the vacuum on (`hw.gripper("close")`),
the cup grips the door when it comes within 1 cm of it; `"open"` lets go.
`state()["door"]` gives the simulated truth: `deg`, `knob_deg`, `locked`, `gripped`.

The task that opens it is `team_solution/door.py`, a client of the hardware server like
`make run`. It moves with the server's calls only (`move_joints`, `move_path`, `gripper`,
`state`):

```bash
make mujoco-door                          # one window: the cell + the task, over HTTP
make mujoco-door MUJOCO_ARGS="--latch-deg 90"   # the door latches at 90° (or press Enter)
make mujoco-door MUJOCO_ARGS="--cabinet 0.05 -0.05 -3 2 -4"   # moved, turned, leaning
make mujoco                               # or as on the hardware PC: terminal 1, the cell
make door URL=http://localhost:8081       # terminal 2, the task
make door-plan                            # how close each stage comes to the cell and itself
```

Where things are comes from `team_solution/door_cell.json`, the CAD's poses in the robot's base
frame (`make door-cell` measures them; a test fails when the file and the model disagree). In
the simulation that is all: no camera. How far the door popped is the simulation's truth.

1. **Push the knob.** The cup meets the front edge of the knob's upper half, turned 50° away
   from the door and pitched 15° down, and pushes 7 mm back: the knob turns about 22° (it
   releases at 15°, stops at 30°). The ECBPi is 76 mm across and the knob sticks out 25 mm, so
   the turn keeps its body 1.8 cm off the door's edge. Then it backs off clear of the edge,
   which comes forward as the door pops (about 8.5°).
2. **Grip the door's free edge and swing it open in one go.** The cup comes in on a diagonal
   (out of the edge and in front of the door) onto the edge, 24 cm below the knob, its axis
   level, and the arm swings it along the arc about the hinge, a waypoint per 2°, asking
   `latched` every 4°, until it latches or reaches 100°. Then it lets go, leaves on the same
   diagonal and up, folds in and goes home.

Why the edge: holding the front, no arm configuration follows the door to 100° (past about 85°
the front faces away from the robot and the forearm, reaching round the door, hits it), and
the wrist's D455 hits the forearm from about 50°. The edge turns towards the robot as the door
opens. It is also forgiving: the edge is 11 cm deep and 1° moves it 1 cm across, so the cup
lands on it even if the door isn't where the task thinks. In the cell, with the door popped
9.4° and the task assuming anything from 3° to 15°, it gripped and opened the door; the door
ended about as far off 100° as the guess was off. The catch: the cup pulls the door sideways
to its axis, so the vacuum holds it by friction, not straight on.

**The plan is checked.** `plan_push` and `plan_open` return the stages (waypoints, the
door's angle at each, whether the cup may touch; and the way off the door from every angle the
swing can stop at); `open_door` runs them and
`mujoco_cell/door_plan.py` checks the same ones. It follows every stage as the server moves it
(joint interpolation, a check every 0.05 rad) and measures the distance from every part of the
arm, the ECBPi, the cup and the D455 to the door, knob, cabinet, table and floor, and between
arm links that aren't neighbours. Only the cup may touch the knob or the door, and only where
the stage says so. With the door popping 3-14° and latching at 90° or 100°:

| stage | to the cell | to itself |
|---|---|---|
| to the knob | 9.0 cm | 4.2 cm |
| push the knob, back off | 1.8 cm (ECBPi - door's edge) | 4.2 cm |
| to the door's edge | 10.4 cm | 4.2 cm |
| onto the edge, swing, off | 2.5 cm (ECBPi - door) | 4.2 cm |
| fold in, home | 7.4 cm | 4.2 cm |

A test keeps every stage 1.5 cm clear. The shapes are the parts' convex hulls, a little bigger
than the parts. `python -m mujoco_cell.door_plan --search` reruns the search that chose the grip
(edge heights, the cup's roll about its axis, arm configurations, each followed through the
whole swing).

**A cabinet away from the CAD.** On the robot, `--perceive` finds the cabinet by ICP; it
won't stand exactly where the CAD has it. The plan is then solved again, each waypoint pinned
to its twin in the checked plan: the cabinet is moved from the CAD's pose to the found one in 8
steps, each waypoint solved from where it was the step before, so the arm keeps the same shape
(elbow side, wrist) and only moves a little. A waypoint that would flip the elbow or move a
joint more than 90° stops the task. `make door-plan DOOR_PLAN_ARGS=--range` checks that over
every combination of the cabinet moved ±5 cm in x and y, turned ±3°, leaning ±4° away from
the robot and ±4° sideways, with the door popping 3° and 14° (486 plans, about 5 minutes on 16
cores). Every plan keeps 1.7 cm from the cell and 4.2 cm from itself; 27 can't be planned
because the arm can't reach that far: all but one with the door popping only 3°, and all leaning
away or 5 cm further (the knob and a nearly shut door's edge are at the UR20's full stretch).
Those stop before the arm moves. `CHECKED` in `team_solution/door.py` is that range; a cabinet
found outside it stops the task after homing, before any other motion. The door's opening is
also solved before the knob is pushed, so it won't unlatch a door it can't open (at the usual
10°; a 3° pop at a far cabinet is only found out after the push). See it in the simulation:
`make mujoco-door MUJOCO_ARGS="--cabinet DX DY YAW LEAN_AWAY LEAN_X"` (the task is told where
the cabinet is, as `--perceive` would find it), and its clearance with
`python -m mujoco_cell.door_plan --cabinet ...`.

Two things in the plan are there for the wrist's singularity (joint 5 at 0: the cup's axis
level and square to the arm's plane, where joints 4 and 6 turn freely). The swing passes through
it about 48° in; with the cup's axis kept level it goes straight through with the wrist still,
while an axis tilted with the cabinet's lean made the wrist turn half over within a few degrees
(the cup left the arc by 36 mm). The knob push sat on it, and a 4° lean spun joints 4 and 6 by
1.9 rad: it is pitched 15° down. If the cell's layout changes, run `--range` again.

`state()["door"]` is the simulation's truth. The task uses it in three places, marked *sim
only*: how far the door popped, whether the cup gripped (the ECBPi's signal isn't read yet), and
`sim_latched`, which stands in for the floor latch's sensor. On the robot the door latches when
you **press Enter** in the terminal; put your sensor's check in its place (`latched(hw)` in
`open_door`).

**With MoveIt.** `make door-moveit` runs the same task with its free moves (home, to the knob,
to the door's edge, home again) planned by MoveIt around the cell instead of the fixed joint
moves; see [ros_docker.md](ros_docker.md#the-door-task-with-moveit).

### Testing the localisation on the robot

`make locate` (`team_solution/locate.py`) tests the camera part alone. Teleop the arm to where
the D455 sees the cabinet's front (0.8-1.5 m away; it reads no depth nearer than 0.4 m), then:

```bash
make locate                                         # look only: no motion
make locate LOCATE_ARGS="--near"                    # + move to 0.5 m off the knob, refit
make locate LOCATE_ARGS="--near --push"             # + push the knob (the door task's plan)
make locate LOCATE_ARGS="--guess 0.2 0 10 --wide"   # the cabinet far from the CAD's pose
make locate LOCATE_ARGS="--record"                  # keep the frames for the desk
python -m team_solution.locate --replay data/locate/<time>/far   # at the desk
```

For each fit it logs where the cabinet is against the CAD (the numbers `CHECKED` limits), the
rms and inlier share, whether the door task would accept it, the knob's position, and which
hand-eye it used: the server's `extrinsics`, else `data/hand_eye.json`, else our slot-8.12.
calibration. It writes `data/locate/<time>/overlay_*.png`: the fitted CAD on the colour image
where the camera sees it, green where the measured depth agrees within 1.5 cm, red where not,
the knob yellow. Mostly green and on the cabinet: camera model, hand-eye and fit agree. Shifted
and red: check the hand-eye first. Every motion asks first and runs at `--scale` 0.1 by
default. The moves to the knob view and, before `--push`, to home are plain joint moves from
where you left the arm, **not collision-checked**: leave it with a free way home and watch.
From home, the push is the door task's checked plan, and it goes back home the way it came.

### Watching it in 3D

`--viz` (`team_solution/viz.py`, with [Rerun](https://rerun.io), as in ctrl_weld) shows a run
live: the arm (from its joints, 10 times a second, with the tool's shapes), the D455 where it
took each look with its colour and depth images, the depth cloud, the cabinet where the CAD has
it (grey) and where the fit put it (green, door blue, knob yellow), each stage's cup path, the
fit's numbers (rms, inliers, shift from the CAD, overlay agreement) and the log. Install it once
(`make install-viz`: `rerun-sdk` 0.39 or newer, needs internet), then:

```bash
make locate LOCATE_ARGS="--viz web"                  # open the URL it logs
make locate LOCATE_ARGS="--near --push --viz web"
make door DOOR_ARGS="--confirm --scale 0.1 --viz web"
make locate LOCATE_ARGS="--viz save:data/locate.rrd"   # a file: `rerun data/locate.rrd` later
```

`web` serves the viewer from the script itself (9090 for the page, 9876 for the data, or the
next free ports: it logs the URL to open, with the data port in it); it
keeps serving after the run until you press Enter. From a laptop:
`ssh -L 9090:localhost:9090 -L 9876:localhost:9876 <hardware PC>`, then the same URL. Other
modes: `web:<port>`, `spawn` (the native viewer), `connect[:url]` (one already running).
Without rerun, `--viz` logs a warning and the run goes on without the view; it never stops the
robot or changes a motion.

### On the robot

The robot gets the same commands. In your slot, with a hand on the e-stop, raising the speed
only after each step ran as expected:

```bash
make door DOOR_ARGS="--confirm --scale 0.1"     # then 0.5, then without --scale
```

`--confirm` asks before each stage (Enter = go). While the door opens, Enter = latched.

- **Where the cabinet is:** the CAD's poses, unless you correct them. `--perceive` does that with
  the D455 (`team_solution/perceive.py`, `cabinet.py`: the CAD fitted to the depth by ICP, from
  far and then close to the knob) and measures how far the door popped;
  `DOOR_ARGS="--perceive --dry-run --confirm --scale 0.1"` only looks and logs how far the
  cabinet is from the CAD. Without it the door is assumed to pop 10° (`POP_DEG`); in the cell
  the grip coped with the real pop 6° either side of that.
- **The clearance is the CAD's:** 2 cm at the knob is little if the cabinet stands 2 cm off.
- **The gripper:** the cell's server must drive the ECBPi with `gripper("close")` and `"open"`
  (a tool output, type `digital_output`); on the template it is set up for the 2FG7. That
  configuration is the organisers' to change.

In RViz: drag the goal, then **Plan** and **Execute** ([ros_docker.md](ros_docker.md)). In the
MuJoCo window: left-drag rotates, right-drag pans, scroll zooms. Double-click the door, then
Ctrl + right-drag to push it.

From Python:

```python
from team_solution.hw_client import HardwareClient

hw = HardwareClient("http://localhost:8081")
hw.move_joints([0.4, -1.4, 1.5, -1.6, -1.57, 0.2], speed=0.3)  # takes its real time
f = hw.rgbd()  # the D455's view: colour + depth (0 outside 0.4-6 m, as on the camera)
hw.gripper("close")  # suction on (tool output 0); "open": off
```

## Opening by the knob with the 2FG7

The cell can also be built with our cabinet's real lock and the OnRobot 2FG7 instead of the
CAD's rocker plate and the ECBPi (`--knob`). The lock is a T-handle where the CAD has its knob:
on the door's lock-side edge, 1245 mm up and 37.5 mm deep, its axis square to the edge. It is a
black **T**: a bar (16 × 55 × 12 mm) on a stem, the axis through the bar's middle. A white disc
(14.5 mm) sits on the bar's face, on the axis. Its sizes are in `team_solution/knob.yaml`, read
by both the task and the cell: put the measured values there, mainly `width_mm` (the bar across,
what the fingers close on) and `disc_height_mm` (the disc's face above the door's edge: the
plane's offset). `team_solution/knob.py` opens the door by it, following
"Plane-Constrained Monocular Grasping of a T-Handle Cabinet Lock":

1. **Far look, 45 cm:** at where the CAD has the knob, slanted 30° towards the robot. Square to
   the edge at 45 cm is 1 m beside the cabinet, out of the UR20's reach. OpenCV finds the disc:
   `HoughCircles` gives candidates, and `fitEllipse` on its outline gives a sub-pixel centre.
   The disc's centre is where the camera's ray through that pixel meets the edge's plane from
   the CAD, moved out to the disc's face. The ray uses the intrinsics, the hand-eye, and the
   flange pose of the frame. No depth is used: the D455 reads none this close. Checks:
   - the disc's size must fit its distance (±15 %);
   - the view at most 35° off square;
   - the bar within 15° of upright (threshold, `connectedComponents`, `minAreaRect`).
2. **Near look, 22 cm:** square to the edge, in front of what the far look found. The two looks
   must agree within 1 cm.
3. **Grip:** in front of the knob (free move), then straight in. The fingers close on the
   bar's **sides**, across its 16 mm. That needs the 2FG7's fingers mounted **inwards**
   (external grip 1–39 mm); the cell's are outwards (33–71 mm), which can't close below 33 mm.
   The sim has them inwards. On the robot the fingers must be flipped and the server's range
   changed: ask the organisers. The gripper comes in turned 10° towards the robot about the
   bar's length (square in, the wrist is out of reach; under 8°, the arm flips during the
   pull). Slanted, the fingers meet the bar's corners, so the expected width is
   `grip_mm()` = W·cos 10° + D·sin 10° = 17.8 mm. It must stop there ± 1.5 mm with
   `grip_detected`, or the task backs out.
4. **Turn** the knob 90°, its top towards the door's front, about its axis. The axis is at the
   bar's middle, where the fingers hold it, so the gripper turns in place. The latch releases at
   60°.
5. **Pull the door open to 90°** round the hinge, holding the knob all the way: the fingers let
   go only there. The edge turns towards the robot as the door opens, so the arm follows it
   easily; the door task grips the edge for the same reason. Then back 12 cm along the
   gripper's axis, and home.

```bash
make mujoco-knob                                   # one window: the cell + the task
make mujoco-knob MUJOCO_ARGS="--knob 0.02 -0.015"  # the knob 2 cm to the front, 1.5 cm lower
make knob-plan                                     # how close each move comes to the cell, itself
make mujoco-knob-cell                              # or: terminal 1, the cell (http://localhost:8081)
make ros-mujoco                                    # terminal 2, MoveIt (headless: add rviz:=false)
make knob-moveit URL=http://localhost:8081         # terminal 3, the task, free moves by MoveIt
make knob URL=http://localhost:8080 KNOB_ARGS="--confirm --scale 0.1"   # the robot: YOUR SLOT
```

The ROS image needs OpenCV: run `make ros-setup` once to rebuild it. `make install` adds
`opencv-python-headless` to the venv.

**MoveIt** (`team_green_ros`'s `knob_task`) plans the free moves around the cell: home, both
looks, in front of the knob, and home with the door open. Its scene has the door without the
CAD's rocker, the lock, and the 2FG7 and D455 on the flange. It also has a ceiling at 1.58 m,
under the server's 1.6 m workspace: once, MoveIt's way home went over the top to 1.601 m, and
the server refused it. The moves in contact (in, the turn, the pull, out) are this task's
straight lines and arcs. `make knob-plan` checks them: every move keeps 1.5 cm from the cell
and from the arm itself. While holding the knob, the fingertips keep 1.2 cm off the door's
edge, checked at 1 cm: they move with the door, so that gap doesn't close. In the cell, the
camera found the knob within 0.3 mm, also when moved 2.5 cm. The task gripped it at 18.5 mm,
turned it 90° and pulled the door to 90°.

**Seeing the detection in RViz:** `make knob-moveit` (with `make ros-mujoco` running) publishes
what OpenCV found; `plan.rviz` shows it:
- *Knob detection (task looks)*, `/knob/detection`: the frame of each look the task acts on,
  with the disc found (green circle and centre), the bar (green line), the search box round
  where the CAD has the knob (grey box, × at the CAD's position), or why it found nothing (red).
  The grip is planned from the green disc, not from the CAD: with the knob moved
  (`--knob 0.02 -0.015`) the × is 25 mm off and the circle is on the disc.
- *Knob camera (live)*, `/knob/camera`: the same detector on the wrist camera, 2 Hz
  (`KNOB_ARGS="--live-hz 5"`; 0: off). While gripping, the camera is above the knob and sees
  no disc.
- *Knob* markers, `/knob/markers`: the CAD's knob (grey), the looks' disc and bar (green), the
  live one (yellow), in 3D with the robot.

`knob.annotate(frame, cell, guess, look)` draws the same image without ROS.

In the cell, the fingers grip only if the bar is really between them: across the closing
direction within 15°, inside both fingers, and at least 4 mm of each pad on it. Then the knob is
welded to the tool and turns, and the door swings with it. `state()["door"]["held"]` says so.
Otherwise the fingers close to 1 mm on nothing.

**Before the robot:** these are guesses, so measure them:
- the bar's width, length and thickness, the disc's height and diameter (`knob.yaml`);
- which way the knob turns and how far (`TURN`);
- the grip force it needs (`GRIP_FORCE`);
- the 2FG7's finger length and width (`TWOFG_*`, `TCP_Z`).

The detector is tuned on rendered images. Take D455 frames of the real knob at 45 and 22 cm
before trusting it.

## What it does and doesn't do

- **Same rules as the server.** It is `SimHardware` inside: joint limits, workspace box, speed
  caps, trajectory start tolerance, `409 busy` during a motion, `stop()`. A plan it refuses would
  be refused on the robot.
- **Motions take their real time** and play in the window. Joint moves and straight-line moves are
  shown as joint interpolation (the end pose is exact).
- **The arm is kinematic.** It goes where it's commanded and pushes the door aside if it hits it.
  Nothing stops it; collisions are yours to avoid, as on the robot.
- **The camera is ideal:** no lens distortion (`intrinsics.model` is `none`), no noise. `extrinsics`
  is the simulated truth, so `geometry.camera_to_base` works directly.
- **Suction grips the door only** (a ball joint at the cup's tip, no force limit): nothing else
  is picked up.
- **Suction always grips** within 1 cm (or pressed up to 2.5 cm in), whatever the seal. The real cup needs a flat, clean
  spot and some time to reach vacuum.
- **The latch and the knob are guesses:** the knob's travel (30°), spring and the 15° that
  release it; the latch's spring (60 N m/rad up to 10°) and the hinge friction (4 N m).
- **No floor latch:** `sim_latched` reads the door's angle. Upright, the hinge's friction holds
  the door where it is let go; with the cabinet leaning away it swings back shut, and it pops
  less (3.5° at a 2° lean).
- Not modelled: cables, other teams' points. The cabinet stands where the CAD has it unless the
  server is started with `--cabinet`.
