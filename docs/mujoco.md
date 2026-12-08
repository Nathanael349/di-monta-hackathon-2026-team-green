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

```bash
make mujoco-door                       # watch: turn the knob, grip the door, swing it to 80°
make mujoco-door MUJOCO_ARGS="--rate 3"  # three times faster
```

`mujoco_cell/door_demo.py` takes its targets from the model, not the camera, and moves only with
the server's calls (`move_joints`, `move_path`, `gripper`). The cup meets the front edge of the
knob's upper half, turned 30° away from the door (its body would hit the door's edge), and
pushes 6 mm back, then backs off clear of the door's edge, which comes forward as the door
pops. It grips the door where it stopped (`state()["door"]["deg"]`), square to the face, which curves top to bottom. After
the swing, the arm folds in before it turns home: a straight joint move home goes through the
open door.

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
- **The latch and the knob are guesses:** the knob's travel (30°), spring and the 15° that
  release it; the latch's spring (60 N m/rad up to 10°) and the hinge friction (4 N m).
- Not modelled: the cabinet's 4° lean, cables, other teams' points.
