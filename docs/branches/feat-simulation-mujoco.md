# Branch `feat/simulation-mujoco`

The cell in MuJoCo, and the door-opening tasks developed and checked in it before the robot.
The tasks run against the hardware server's HTTP interface, so the same code drives the
simulated cell (`http://localhost:8081`) and the robot (`http://localhost:8080`, our slot only).
In detail: `docs/mujoco.md` (cell, door task, knob task) and `docs/ros_docker.md` (MoveIt).
History: `git log main..feat/simulation-mujoco`, `CHANGELOG.md` (Unreleased).

Last updated: 2026-12-10, at commit `602e6e2` (all pushed; merged to main by the user through
GitLab MRs).

## The goal

Open the cabinet's door. There are two ways, both in the branch:

1. **Door task, suction** (`team_solution/door.py`, older): the ECBPi cup pushes the CAD's
   rocker knob, holds the door's free edge and swings it open. The cabinet is found by ICP of
   its CAD on the D455's depth (`cabinet.py`, `locate.py`).
2. **Knob task, 2FG7** (`team_solution/knob.py`, current work): this follows the document
   "Plane-Constrained Monocular Grasping of a T-Handle Cabinet Lock". The real cabinet has a
   T-handle lock, a black bar with a white disc on it. Steps:
   - The wrist camera finds the disc with OpenCV.
   - The pixel's ray meets the door edge's plane from the CAD.
   - The 2FG7 grips the bar, turns it 90°, and pulls the door to 90° without letting go.
   - MoveIt plans the free moves.

## Map

| | |
|---|---|
| `mujoco_cell/world.py` | builds the MuJoCo cell from CAD: UR20, table, machine, door with latch; `lock="thandle"` + `gripper="2fg7"` for the knob task |
| `mujoco_cell/server.py` | `MujocoHardware`: `SimHardware`'s rules plus physics, camera, gripper; HTTP like the real server. `--knob [DX DY]` |
| `mujoco_cell/knob_demo.py` | `make mujoco-knob`: one window, cell + knob task |
| `mujoco_cell/knob_plan.py` | `make knob-plan`: clearance of every knob-task move against the cell and the arm |
| `mujoco_cell/door_plan.py`, `door_demo.py`, `door_cell.py` | the same for the suction door task; `Clearance` checker |
| `team_solution/knob.py` | the knob task: detection (`find_disc`, `find_bar`, `look`, `detect`, `annotate`), plan, `open_by_knob`, CLI |
| `team_solution/knob.yaml` | **the knob's measured sizes**: bar width/length/thickness, disc height above the edge, disc diameter. Read by the task and the cell |
| `team_solution/door.py`, `door_cell.json` | door task (suction); the CAD's poses for both tasks |
| `team_solution/cabinet.py`, `locate.py`, `intake.py`, `sweep.py` | ICP localisation, `make locate` (`--planar`, `--intake`), `make collect` / `sweep` |
| `team_solution/scene.py`, `viz.py` | collision scene for MoveIt; Rerun 3D view (`--viz web`) |
| `ros2_ws/src/team_green_ros/` | MoveIt in Docker: `moveit_planner.py` (scene, tool, extras, ceiling 1.58 m), `door_task.py`, `knob_task.py` (+ RViz topics), `config/plan.rviz` |
| `tests/test_mujoco_cell.py`, `tests/test_solution.py` | the cell, both tasks end to end, detector on synthetic images |

## Running it

```bash
make mujoco-knob                                   # cell + knob task in one window
make mujoco-knob MUJOCO_ARGS="--knob 0.02 -0.015"  # knob moved off the CAD: the camera finds it
make knob-plan                                     # clearances of every move
# with MoveIt and the detection in RViz (three terminals):
make mujoco-knob-cell MUJOCO_ARGS="--knob 0.02 -0.015"
make ros-mujoco
make knob-moveit URL=http://localhost:8081
# the robot, OUR SLOT ONLY, someone at the e-stop:
make knob URL=http://localhost:8080 KNOB_ARGS="--confirm --scale 0.1"
```

RViz (`plan.rviz`) shows three things:
- `/knob/detection`: each look the task acts on, annotated.
- `/knob/camera`: the detector live at 2 Hz (`--live-hz`, 0 to turn it off).
- `/knob/markers`: the CAD's knob in grey, the detections in green, the live one in yellow.

`make mujoco-knob` has no ROS, so it can't feed RViz.

## The knob task: state and decisions

- **Perception is real, not hardcoded.** The CAD position only aims the camera and limits the
  search to ±6 cm (`ROI`). The disc comes from OpenCV `HoughCircles`, refined by `fitEllipse`,
  and the bar from threshold + `connectedComponents` + `minAreaRect`. The ray is intersected
  with the edge plane, offset by `disc_height_mm`. No depth is used: the D455 reads none this
  close. Checks:
  - the disc's size fits its distance within ±15 %;
  - the view is ≤ 35° off square;
  - the bar is within 15° of upright;
  - the far and near looks agree within 1 cm.

  In the cell, the knob is found within 0.3 mm, also when moved 25 mm.
- **Lock geometry.** The lock is on the door's lock-side edge, where the CAD has its knob: axis
  point (door frame) `[0.605, 1.245, 0.0375]`, axis square to the edge (`LOCK_ROT`). It is a
  **T**: the axis goes through the bar's middle, with the white disc on the axis. The user asked
  for the T, and for the side edge rather than the door's hole.
- **Grip: sideways.** The fingers close across the bar's 16 mm width. This needs the 2FG7
  **fingers mounted inwards** (external grip 1–39 mm). The cell's real 2FG7 has them outwards
  (33–71 mm). The sim simulates them inwards (`world.TWOFG_RANGE_MM`; `server._fingers_inwards`
  swaps `sim_hw`'s range under a lock). On the robot, the organisers must flip the fingers and
  change the server's gripper range.
- **Reach.** Square to the edge is out of the UR20's reach, so:
  - the far look (45 cm) is slanted 30° towards the robot (`FAR_SLANT`);
  - the near look is at 22 cm, square;
  - the gripper comes in turned `APPROACH` = 10° about the bar's length. Under 8°, the arm
    flips during the pull. Tilting about the closing axis doesn't reach.

  At 10°, the fingers meet the bar's corners. The expected width is
  `grip_mm()` = W·cos θ + D·sin θ = 17.8 mm, tolerance ±1.5 mm. The sim measures 18.5 mm.
- **Turn and pull.** The task turns the knob 90° (`TURN`); the sim's latch releases at 60°. It
  then pulls the door to 90° (`MAX_OPEN`) in chunks, holding the knob all the way ("don't leave
  it midway"). It lets go only at the end, backs out 12 cm along the tool axis, and goes home.
- **MoveIt** plans the free moves:
  - home;
  - both looks;
  - in front of the knob (`pre`, 8 cm);
  - home with the door open.

  Its scene has the door without the CAD's rocker, the lock box, and the 2FG7 + D455 on tool0.
  It also has a ceiling at 1.58 m, because the server's workspace limit is z ≤ 1.6 m and MoveIt
  once planned to 1.601 m. The contact moves (in, turn, pull, out) are the task's own lines and
  arcs, checked by `make knob-plan`:
  - cell ≥ 1.5 cm;
  - fingertips ≥ 1 cm off the door (measured 1.1 cm);
  - arm self ≥ 1.1 cm.
- **Sim physics.** The grip is a MuJoCo weld (`eq "grip"`) made only if the bar is really
  between the fingers: across the closing direction within 15°, inside both pads, ≥ 4 mm of each
  pad on it. Knob armature 0.01 and spring 0.3 make the held knob track within 0.15°.
- **ROS image** needs `python3-opencv` (in `docker/ros2.Dockerfile`; `make ros-setup` rebuilds
  it). The venv has `opencv-python-headless`.

## Open items / before the robot

- **Measure the real knob** and put the values in `team_solution/knob.yaml`, mainly
  `width_mm` and `disc_height_mm`. Building the cell fails if the sizes leave no room for the
  stem.
- Get the organisers to mount the 2FG7 **fingers inwards** and set the server's range to match.
  Until then the sideways grip can't run on the robot.
- Still guesses, to measure:
  - the turn direction and angle (`TURN`);
  - the grip force (`GRIP_FORCE` 60 N);
  - the finger length and width (`TWOFG_*`, `TCP_Z` 0.138).
- The detector is tuned on rendered images. Record D455 frames of the real knob at 45 and 22 cm
  and test on them before trusting it.
- The live RViz view adds two `rgbd` requests a second on the server. Use `--live-hz 0` in the
  slot if that matters.
- Possible next step: show the detection in the Rerun web view too (`--viz web` exists for
  locate / door).

## The suction door task (earlier on this branch)

Working in the cell, with MoveIt (`make door-moveit`) and checked over 486 cabinet poses
(`make door-plan DOOR_PLAN_ARGS=--range`). `make locate` tests the localisation on the robot from a
teleoped pose; `--planar` fits from close to the door, and `--intake` finds the cabinet by its round
intake. Frame collection: `make collect`, `collect-moving`, `sweep`. See `docs/mujoco.md` "The
door" and `CHANGELOG.md`.
