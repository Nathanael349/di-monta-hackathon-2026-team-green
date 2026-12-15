# Demo day, 15.12.: what to run

Every command runs from the repo root. Ctrl-C stops any of them.

| Where | Server URL | Values |
|---|---|---|
| Own PC, MuJoCo cell | `http://localhost:8081` (`make mujoco-knob-cell`) | the code's own; `robot.yaml` is skipped on a sim |
| Own PC, latch sim | port 8082, started by the make target | the code's own |
| Hardware PC (our slot) | `http://localhost:8080` | `team_solution/robot.yaml`, logged as `params: ...` at the start |

## 1. Captures and ICP fit in RViz (no robot)

```
make capture-view
```

This shows the 3 depth captures from 14.12. (`data/captures/20261214-101113-live`, live1–3) with the arm at live1. ICP runs first on the host and takes a few seconds.

What to show in RViz:
- coloured depth from each capture, and the merged fit (green);
- the ICP plane (green square, normal arrow) and the knob area (sphere);
- the depth-only RANSAC plane (cyan) with the per-pixel normals.

Options:
- The arm in another pose: `make capture-view CAPTURE_ARM=live2`.
- Single fits and labels: tick them in RViz's Displays panel.

Numbers for the slide (ICP plane vs the marker, marker side estimated at 76 mm): within **1.5°**
(rx +0.3°, ry +1.5°), **7 mm** along the normal. Per pose: 5.0 / 6.4 / 9.9 mm.

## 2. Latch workflow in the sim (no robot)

The whole thing in one window: knob found, gripped, turned; the door opened past the latch and back onto it; the latch marker seen; the TCP square to the inner face; then the nut and the module jobs.

```
make latch-sim                                  # face from ICP
make latch-sim LATCH_ARGS="--aruco"             # face from the knob's marker
make latch-sim LATCH_ARGS="--aruco --rate 2"    # twice real time
```

With RViz as well (the step, the knob, the hinge from the force, the path):

```
make latch-sim-rviz LATCH_ARGS="--aruco"
```

If another RViz is open, prefix the command with `ROS_DOMAIN_ID=43`.

Useful flags (in `LATCH_ARGS`):

| Flag | What it does |
|---|---|
| `--confirm` | asks before each step (Enter = next) |
| `--no-jobs` | stops square to the door's face (no nut, no module) |
| `--no-feel` | opens to `--open-deg`, without waiting for the force to feel the latch pass |
| `--latch-only` | the door already on the latch: only the marker and the alignment |
| `--headless` | no window (logs only) |

## 3. Knob task in the sim (before going to the robot)

Rehearse exactly what will run on the robot. Use two terminals.

```
make mujoco-knob-cell MUJOCO_ARGS="--aruco --cabinet 0.0571 0.0336 -1.594"   # terminal 1
make knob-workflow URL=http://localhost:8081 WORKFLOW_ARGS="--aruco"         # terminal 2
```

Keep the `--cabinet`: without it, the cabinet is at the CAD pose and pose3 looks at the marker
from too oblique an angle (the "colliding with the cabinet" run).

To show the bug fixes, use the knob demo with the end stop's 44 N strain added:

```
make mujoco-knob MUJOCO_ARGS="--as-found --end-stop-load"               # without the fixes
make mujoco-knob MUJOCO_ARGS="--as-found --end-stop-load --bug-fixes"   # with them
```

`--bug-fixes` does two things:
- it retakes the force baseline once the door moves;
- it plans each arc chunk from the gripper's actual pose.

## 4. Knob task on the robot (our slot)

Before you start:
- Someone is at the e-stop.
- The pendant speed slider is at 100 %.
- Check `team_solution/robot.yaml`, especially the `aruco:` block, against the marker on the door:
  - robot.yaml has `DICT_4X4_50`, id 7, 93 mm;
  - the 14.12. morning captures saw `DICT_5X5_100` id 0 (about 76 mm);
  - measure the black square with a ruler and put that in `side_mm`.
- Measure `knob.face_above_plate_mm` with a calliper if you can. It is still a guess (21).

Each new run goes 10 % → 50 % → 100 %.

```
# 1. find the knob only, 10 %
make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--aruco --confirm --scale 0.1 --find-only"

# 2. the whole task, 10 %, only to 20°
make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--aruco --confirm --scale 0.1 --open-deg 20"

# 3. 50 %, then full speed
make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--aruco --confirm --scale 0.5"
make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--aruco"
```

Check RViz at each step:
- pose3 sees the marker (blue square); otherwise the workflow tries pose2;
- the two looks at the knob agree (green knob);
- the path to the knob is clear.

### Flags to try on the robot (`WORKFLOW_ARGS`)

| Flag | When |
|---|---|
| `--aruco` | the face from the marker. Without it: from ICP (depth at `--icp-poses`) |
| `--confirm` | ask before each step. Keep it on for anything new |
| `--scale 0.1` / `0.5` | speed. Overrides `robot.yaml`'s `speed_scale` |
| `--find-only` | find the knob, then go home. No grip |
| `--open-deg 20` | pull the door only this far (default 90) |
| `--no-bug-fixes` | without the bug fixes (`robot.yaml` turns them on) |
| `--detector opencv` | the knob model finds nothing: use OpenCV's circle instead |
| `--near-look` | the 18 cm square look before the grip (default: straight in) |
| `--order pose2 pose3` | look for the marker from pose2 first |
| `--marker-id 0 --marker-dict DICT_5X5_100 --marker-side 0.076` | a different marker without editing robot.yaml (side in **m**) |
| `--params none` | ignore robot.yaml: the code's own values |
| `--params FILE` | another values file |

### Changing values at the robot

Edit `team_solution/robot.yaml`; the next run picks it up. A typo in a key stops the run before
anything moves. The ones most likely to change:

| Key | Now | Note |
|---|---|---|
| `gripper.grip_force_n` | 80 | 40 slipped on 10.12.; the server's max is 80 |
| `gripper.open_gap_mm` | 37.1 | the real gap, fully open |
| `knob.turn_max_deg` | 15 | the end stop was at 11.5° on 14.12. |
| `knob.ease_deg` | 0 | easing off let the latch catch again on 11.12. |
| `aruco.*` | 4X4_50 / 7 / 93 | see the checklist above |

### If something goes wrong

- **"failed stalled" at the end of a move**: the end hold (0.3 s) should prevent it. Note the
  step and tell us.
- **The grip says it is empty but holds the bar**: holding is judged by the width (≥ 18 mm), not
  by `grip_detected`. Check `held_min_mm`.
- **The marker is not found**: check the dict and id in robot.yaml, then try `--order pose2 pose3`.
- **The marker is found but the knob position is off by a few cm**: the marker side is wrong. A
  wrong side by x % moves the marker's distance by x %.
