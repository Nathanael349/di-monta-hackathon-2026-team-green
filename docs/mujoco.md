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
`make run`. It sees the cabinet with the D455 and moves with the server's calls only
(`move_joints`, `move_path`, `gripper`, `rgbd`, `state`):

```bash
make mujoco-door                          # one window: the cell + the task, over HTTP
make mujoco-door MUJOCO_ARGS="--cabinet 0.05 -0.03 3 --depth-noise 0.004 --latch-deg 90"
                                          # cabinet 5 cm, -3 cm, 3° off the CAD; noisy depth;
                                          # the door latches at 90°
make mujoco                               # or as on the hardware PC: terminal 1, the cell
make door URL=http://localhost:8081       # terminal 2, the task
```

1. **Detect the cabinet.** From a far view (about 1 m), the cabinet's CAD (`models/`, placed as
   in `team_solution/door_cell.json`) is fitted to the depth by point-to-plane ICP. It starts
   from 15 guesses (turned up to ±8°, 8 cm nearer or further) and keeps the best. Then, from
   0.5 m off the knob, it is fitted again to the points around the knob. The D455 sees nothing
   nearer than 0.4 m, so this is the last correction before contact. In the cell, with depth
   noise of 4 mm at 1 m, it found the knob to within 1.5 mm and the turn to within 0.1° for a
   cabinet moved 10-12 cm, or turned 4-8° and moved 5-10 cm; one moved 12 cm and turned 10°
   it got wrong.
2. **Push the knob.** The cup meets the front edge of the knob's upper half, turned 30° away
   from the door (its body would hit the door's edge), and pushes 6 mm back. It then backs off
   clear of the door's edge, which comes forward as the door pops.
3. **Detect the door.** From the far view: the angle about the detected hinge at which the
   door's CAD covers the most points. Under 2° means the latch didn't release: it stops.
4. **Grip the front** square to its face, 1° less open than detected (the cup presses the free
   door back rather than stopping short of it), and swing it along the arc about the hinge to
   76°, one waypoint per 2°.
5. **Grip the inside and swing it until it latches.** Past about 85° the front faces away from
   the robot, and the forearm, reaching round the door's edge, hits it. So the cup lets go,
   the arm folds in and pans round the door's free edge to 0.5 m off its inside. There the
   camera measures the door's angle again. The cup grips the inside and swings the door on, 4°
   per move, until `latched` says so or it reaches 100°. Then it lets go, backs off, folds in
   and goes home.

`state()["door"]` is the simulation's truth. The task logs it next to what it detected, and uses
it in two places only, both marked *sim only*: whether the cup gripped (the ECBPi's signal
isn't read yet), and `sim_latched`, which stands in for the floor latch's sensor. On the robot
the door latches when you **press Enter** in the terminal; put your sensor's check in its place
(`latched(hw)` in `open_door`). `make door-cell` measures `door_cell.json` in the CAD; a test fails
when the file and the model disagree.

### On the robot

The robot gets the same commands. Before contact, in your slot, with a hand on the e-stop, and
raising the speed only after each step ran as expected:

```bash
make door DOOR_ARGS="--dry-run --confirm --scale 0.1"   # detect the cabinet only: logs how far
                                                        # it is from the CAD
make door DOOR_ARGS="--confirm --scale 0.1"             # then 0.5, then without --scale
```

`--confirm` asks before each stage (Enter = go). While the door opens, Enter = latched.

- **Camera pose:** the frame's `extrinsics` if the server sends them, else our calibration in
  `data/hand_eye.json`. A hand-eye error moves everything the camera sees by as much.
- **The real depth is worse** than `--depth-noise`: edges, the black door, reflections. Look at
  the logged rms and inlier share. In the cell the far fit has an rms of 2-3 mm with 30-50 %
  inliers, and the knob fit about 1 mm with over 80 %.
- **The search covers ±8° and about ±10 cm** from the CAD's placement. Further off, ICP can
  settle on a wrong fit: check the logged correction in the dry run.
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
