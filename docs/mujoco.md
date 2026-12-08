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
make mujoco                               # or as on the hardware PC: terminal 1, the cell
make door URL=http://localhost:8081       # terminal 2, the task
make door-plan                            # how close each stage comes to the cell and itself
```

Where things are comes from `team_solution/door_cell.json`, the CAD's poses in the robot's base
frame (`make door-cell` measures them; a test fails when the file and the model disagree). In
the simulation that is all: no camera. How far the door popped is the simulation's truth.

1. **Push the knob.** The cup meets the front edge of the knob's upper half, turned 50° away
   from the door, and pushes 4.5 mm back: the knob turns about 24° (it releases at 15°, stops
   at 30°). The ECBPi is 76 mm across and the knob sticks out 25 mm, so the turn keeps its body
   2 cm off the door's edge. Then it backs off clear of the edge, which comes forward as the
   door pops.
2. **Grip the door's free edge and swing it open in one go.** The cup goes square onto the
   edge, 24 cm below the knob, and the arm swings it along the arc about the hinge, a waypoint
   per 2°, asking `latched` every 4°, until it latches or reaches 100°. Then it lets go, backs
   off, folds in and goes home.

Why the edge: holding the front, no arm configuration follows the door to 100° (past about 85°
the front faces away from the robot and the forearm, reaching round the door, hits it), and
the wrist's D455 hits the forearm from about 50°. The edge turns towards the robot as the door
opens. It is also forgiving: the edge is 11 cm deep and 1° moves it 1 cm across, so the cup
lands on it even if the door isn't where the task thinks. In the cell, with the door popped
9.4° and the task assuming anything from 3° to 15°, it gripped and opened the door; the door
ended about as far off 100° as the guess was off. The catch: the cup pulls the door sideways
to its axis, so the vacuum holds it by friction, not straight on.

**The plan is checked.** `plan_push`, `plan_open` and `plan_leave` return the stages
(waypoints, the door's angle at each, whether the cup may touch); `open_door` runs them and
`mujoco_cell/door_plan.py` checks the same ones. It follows every stage as the server moves it
(joint interpolation, a check every 0.05 rad) and measures the distance from every part of the
arm, the ECBPi, the cup and the D455 to the door, knob, cabinet, table and floor, and between
arm links that aren't neighbours. Only the cup may touch the knob or the door, and only where
the stage says so. With the door popping 3-14° and latching at 90° or 100°:

| stage | to the cell | to itself |
|---|---|---|
| to the knob | 9.3 cm | 3.3 cm |
| push the knob, back off | 2.0 cm (ECBPi - door's edge) | 2.9 cm |
| to the door's edge | 14.6 cm | 2.9 cm |
| onto the edge, swing, off | 2.5 cm (ECBPi - door) | 4.2 cm |
| fold in, home | 14.7 cm | 4.2 cm |

A test keeps every stage 1.5 cm clear. The shapes are the parts' convex hulls, a little bigger
than the parts. `python -m mujoco_cell.door_plan --search` reruns the search that chose the grip
(edge heights, the cup's roll about its axis, arm configurations, each followed through the
whole swing).

`state()["door"]` is the simulation's truth. The task uses it in three places, marked *sim
only*: how far the door popped, whether the cup gripped (the ECBPi's signal isn't read yet), and
`sim_latched`, which stands in for the floor latch's sensor. On the robot the door latches when
you **press Enter** in the terminal; put your sensor's check in its place (`latched(hw)` in
`open_door`).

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
- Not modelled: the cabinet's 4° lean, cables, other teams' points.
