# Branch `feat/simulation-mujoco`

The cell in MuJoCo, and the door-opening tasks developed and checked in it before the robot.
The tasks run against the hardware server's HTTP interface, so the same code drives the
simulated cell (`http://localhost:8081`) and the robot (`http://localhost:8080`, our slot only).
In detail: `docs/mujoco.md` (cell, door task, knob task) and `docs/ros_docker.md` (MoveIt).
History: `git log main..feat/simulation-mujoco`, `CHANGELOG.md` (Unreleased).

Last updated: 2026-12-15 (the robot slot: knob found, gripped, unlocked, door to ~17°); before that 2026-12-14 (the ArUco workflow); before that 2026-12-10, after the robot slot of 10.12. The knob task and the sim now follow
that slot's measurements (`data(1).zip` → `data/session_20261210/`: `SESSION_SUMMARY.md`,
`KNOB_GRASP.md`). The user merges to main through GitLab MRs.

**On the real cell, 10.12.:** hand-eye 0.79 px. The knob was found with OpenCV (`knob.detect`),
gripped, and turned 9.4° clockwise, which unlocked it. The door was opened to 80.7° holding the
knob, and the grip slipped from 70°. That ran as scratchpad scripts on top of this branch's
`knob.py`, not the task itself.

## The goal

Open the cabinet's door. There are two ways, both in the branch:

1. **Door task, suction** (`team_solution/door.py`, older): the ECBPi cup pushes the CAD's
   rocker knob, holds the door's free edge and swings it open. The cabinet is found by ICP of
   its CAD on the D455's depth (`cabinet.py`, `locate.py`).
2. **Knob task, 2FG7** (`team_solution/knob.py`, current work): this follows the document
   "Plane-Constrained Monocular Grasping of a T-Handle Cabinet Lock". The real cabinet has a
   T-handle lock: a black bar with the lock's silver key cylinder (the "disc") on it. Steps:
   - The wrist camera finds the disc with OpenCV.
   - The pixel's ray meets the door edge's plane from the CAD.
   - The 2FG7 grips the bar square and turns it clockwise to its end stop (~10°).
   - It pulls the door to 90° without letting go.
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
| `team_solution/knob_workflow.py` | `make knob-workflow`: face (ICP, or `--aruco`) → wrist 3 round → knob → straight to `open_by_knob(found=)`; RViz node `team_green_ros/knob_workflow.py`, `config/workflow.rviz`; `docs/aruco_marker.pdf` |
| `team_green_ros/knob_workflow.py` (`RvizShow`), `config/workflow.rviz` | `make knob-workflow` / `make latch-sim-rviz` (`--latch`): the step, the cloud, ICP's fit (CAD points), the rough knob + search circle, the knob found, the hinge from the force + the way on (each chunk), the motions, the latch's inner face |
| `team_solution/latch_workflow.py`, `mujoco_cell/latch_demo.py` | `make latch-sim`: knob workflow → door past our latch on the table and back onto it → the door's inner face from the latch's marker → TCP square to it. Latch: `world.BASE_LATCH_*`, `BaseLatch`, `models/base_latch/`; `docs/latch_aruco_marker.pdf` |
| `mujoco_cell/team_parts.py`, `models/door_module/`, `models/arm_tools/` | the team cell model's parts (`team_green_mujoco_sim.zip`, 14.12.) in the latch sim (`build(team_parts=True, arm_tools=...)`): the sensor module (scan, 4 deg lean, collides in convex pieces, no mass), tube, holder, ledges, stud + nut, the lock's cam on the door's inner side; the quick changer under the 2FG7; on the table (`table_tools`) the printed screw remover and a spare fork, free bodies where the reference has them. The fork and the nut runner (`--arm-tools`) are looks only and off: the fork's ring sits in the D455's view and the knob search fails with it |
| `team_solution/module_jobs.py`, `team_solution/door_module.py` | after the latch (`latch_workflow` step 4, `--no-jobs` to skip): the door's pose from ICP's hinge + the latch marker's plane; the nut off with the screw remover (socket sprung 3 mm, the nut waits for it), the module off with the fork (clip, hooks, 22.5 deg swing, lift, laid on the bench). Sim rules in `team_parts.TeamTools` (ideal grips, as the reference); the module is a free 7.5 kg body (weld `nut_on`, connects `holder0/1`, a plate stop behind it). Last run: nut seat 1.4 mm off, module 6 mm from its bench spot, 2.4 deg tilt (the scan's back). GUESSes: the tool's motor (2 turns/s), its stand and the bench's place, the fork's clip |
| `team_solution/knob_net.py`, `models/knob_centre.onnx` | the key cylinder by Rahul's centre detector (ONNX, OpenCV DNN): the robot's detector (`--detector auto`) |
| `team_solution/knob.yaml` | **the measured numbers**: bar width/length/thickness, disc height above the edge, disc diameter, the 2FG7's tips (160 mm) and reading offset (33.9 mm). Read by the task and the cell |
| `team_solution/door.py`, `door_cell.json` | door task (suction); the CAD's poses for both tasks |
| `team_solution/cabinet.py`, `locate.py`, `intake.py`, `sweep.py` | ICP localisation, `make locate` (`--planar`, `--intake`), `make collect` / `sweep` |
| `team_solution/scene.py`, `viz.py` | collision scene for MoveIt; Rerun 3D view (`--viz web`) |
| `ros2_ws/src/team_green_ros/` | MoveIt in Docker: `moveit_planner.py` (scene, tool, extras, ceiling 1.58 m), `door_task.py`, `knob_task.py` (+ RViz topics), `config/plan.rviz` |
| `team_solution/robot.yaml`, `team_solution/params.py` | the values to change at the robot (gripper, turn, forces, ArUco, run defaults), read by the workflows unless the server is a sim (`/api/info` backend); `--params FILE\|none` |
| `team_solution/side_plane.py` | `make side-plane`: the knob's side face as a plane + a rough knob (search round the ArUco, else ICP's knob; size gate); RViz node `team_green_ros/plane_view.py`, `config/plane.rviz` (`make side-plane-view`) |
| `team_green_ros/capture_view.py`, `config/capture.rviz` | `make capture-view`: recorded captures + ICP's fit in RViz, no MoveIt (latched clouds, the arm at `CAPTURE_ARM`); the ICP plane + normal, knob area, the depth RANSAC plane (cyan) + normals. 14.12. (side 76 mm): ICP plane 1.5 deg / 7 mm from the marker |
| `docs/demo.md` | the demo day's commands and flags |
| `tests/test_mujoco_cell.py`, `tests/test_solution.py` | the cell, both tasks end to end, the detector on synthetic images and on the robot's real frames (`tests/data/knob_real/`) |

## Running it

```bash
make mujoco-knob                                   # cell + knob task in one window
make mujoco-knob MUJOCO_ARGS="--as-found"         # the cabinet where it stood on 10.12.
make mujoco-knob MUJOCO_ARGS="--knob 0.02 -0.015"  # knob moved off the CAD: the camera finds it
make knob-plan                                     # clearances of every move
# with MoveIt and the detection in RViz (three terminals):
make mujoco-knob-cell MUJOCO_ARGS="--cabinet 0.0868 0.0083 1.91"
make ros-mujoco
make knob-moveit URL=http://localhost:8081 KNOB_ARGS="--cabinet 0.0868 0.0083 1.91"
# the robot, OUR SLOT ONLY, someone at the e-stop:
make knob URL=http://localhost:8080 KNOB_ARGS="--confirm --scale 0.1"
```

### Continuing on the hardware PC (next slot)

The sideways search and centring, the touch, the probe and the hinge fit have run only in the
sim so far. On the hardware PC:

1. `git fetch && git checkout feat/simulation-mujoco && git pull`. Don't run `make update-hw`
   unless the organisers ask: it overwrites `hw_client.py` and `sim_hw.py`. Run `make check`.
   No credentials on that PC: pull over HTTPS, and type the token in when asked.
2. Localise the cabinet (ICP) as usual and note `DX DY YAW` for `--cabinet`.
3. Put the pendant's speed slider at 100 % (`run_trajectory` refuses otherwise, 409; `--scale`
   does the slowing). Run the first try at 10 %, step by step, with someone at the e-stop, and keep the log:
   ```bash
   make knob URL=http://localhost:8080 KNOB_ARGS="--confirm --scale 0.1 --open-deg 20 --cabinet DX DY YAW" 2>&1 | tee knob_10pct.log
   ```
4. Watch for these, in order:
   - **The open touch.** "the fingers open met something … deep" means a finger landed on
     the bar's front: is the force stop gentle (`GRASP_FORCE` 12 N, peak under the 18 N that
     slides the knob in)? Or
     "nothing in their way": the bar is between the fingers.
   - **The closed touch.** `touch_mm` is the depth from the plane; expect a few mm.
   - **The grip.** "gripped X mm off-centre (… read …): ±1, by the force ±N N". Check that the
     real 2FG7 stops both fingers off-centre: the reading should be about 55.9 + 2·offset, and
     the side force over 10 N. If the force is under 10 N, it falls back to comparing the
     readings. `grip_shift_mm` at the end is how far the look was off (10.12.: ~17 mm).
   - **The turn and the door:** `stiffness_n_mm`, `radial_n`, `hinge_mm`, `force_peaks`.
5. If it all holds: `--open-deg 90` at 10 %, then `--scale 0.5`, then 1. **Measure the force
   drift in the same runs** (no run of its own): `make knob-drift` is `make knob` and then,
   after letting go, the door's arc swept back to shut and open again in free air, 9 cm out,
   still every 10° (≈1–1.5 min at 100 %, the sweep at the free moves' speed), saved to
   `DRIFT_FILE` (`data/knob_drift.json`):
   ```bash
   make knob-drift URL=http://localhost:8080 DRIFT_FILE=data/knob_drift_50.json KNOB_ARGS="--confirm --scale 0.5 --cabinet DX DY YAW" 2>&1 | tee knob_50pct.log
   ```
   The next run takes it out of the force: `KNOB_ARGS="... --drift data/knob_drift_50.json"`.
   One sweep is enough for the table (down and up are two readings at each angle: if they
   differ by more than a few N, the estimate isn't repeatable and the table won't help). The
   minimum for the last slot: the 10 % try to 20° (`knob-drift` too: a 20° sweep, ~20 s), one
   run to 90° with `knob-drift`, and if time is left one with `--drift` to see `radial_n` flat.
6. Bring the logs back (not as `*.zip` in the repo root), and put the measured numbers in
   `knob.yaml` / the constants: the face → edge gap (`EDGE_DEEPER` assumes ~20 mm),
   `TOUCH_FORCE`, `SIDE_FORCE` and `TURN_TORQUE`.

Rehearse it in the sim first: `make mujoco-knob MUJOCO_ARGS="--as-found --eye -0.017"` (the
robot's 17 mm sideways error).

RViz (`plan.rviz`) shows three things:
- `/knob/detection`: each look the task acts on, annotated.
- `/knob/camera`: the detector live at 2 Hz (`--live-hz`, 0 to turn it off).
- `/knob/markers`: the CAD's knob in grey, the detections in green, the live one in yellow.

`make mujoco-knob` has no ROS, so it can't feed RViz.

## The knob task: state and decisions

- **15.12. slot (hardware PC, no Docker for our user):** `--aruco --scale 0.5` found the knob
  (2 looks within 1.2-1.4 mm), gripped it at once (23.4 mm, no touches), turned it to the end stop
  (-10.9 deg) and opened the door to ~17 deg, where `PUSH_STOP` (then 8 N) stopped it 4 times on
  ~10 N. Changes (all in `robot.yaml` where they can be):
  - `python -m team_solution.knob_workflow` ran `main()` in a second copy of the module, so
    robot.yaml's marker (id, size) never reached it: the `__main__` block now calls the imported
    module's `main()`.
  - Marker id 7, 93 mm (ruler), now 12 cm **above** the keyhole: `aruco.knob_below_mm: 120`
    centres the square look and the search on the knob, not the marker (before, the knob was off
    the image at most wrist turns).
  - The net doesn't get the marker blacked out (the black patch halved its peak, 0.75 -> 0.36);
    for OpenCV only the paper's square is blacked out (the old circle hid the handle).
  - The ring model (`vision/center_detector/ring.py`, `ring_model.pt` from `feat/center-detector`)
    refines the centre detector's point (it logs the distance by its size: 0.270-0.296 m, the
    user's 27 cm; the size isn't used, it read 17 % large on a 10.12. test frame). It needs
    torch; without it, a warning and the centre only.
  - `turn_max_deg` 15 -> 20 (the user).
  - `knob.BAR_UPRIGHT`: the black swing handle on the black edge fools `find_bar` (31-75 deg):
    taken upright with a warning instead of an error. So "turned already?" is no longer checked.
  - `knob.touch: false` + `knob.depth_offset_mm: -12`: straight in on the look, no touches (the
    closed-finger touch had found the face 10.7 mm nearer than the look).
  - `PUSH_STOP` 8 -> 20 N, `RETRIES` 3 -> 10: not yet run.
  - RViz without Docker: native ROS Humble, `ros2_ws` built with colcon, the node with the venv on
    `PYTHONPATH`, `config/workflow_native.rviz` (fixed frame `base`, no robot model: no
    `ur_description` on the PC, and another machine's `/robot_description` is on domain 0).

- **The detector on the robot is Rahul's centre detector** (14.12., `knob_net`; OpenCV's circle
  stays for the sim and as `--detector opencv`). Its heatmap peak is the key cylinder's face; the
  ray onto the plane, the bar and the checks are as before, but no size check (it gives no size).
  10.12.'s real frames: 1.1 / 1.4 mm from OpenCV's (peaks 0.91 / 0.78). ONNX fp32: the fp16 file
  is half the size but OpenCV 4.5/4.6 can't read it (the fp32 file runs on the ROS image's 4.5.4). `feat/vision_model`'s YOLO
  (15 phone photos) found nothing in the robot's frames.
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
  **T**: the axis goes through the bar's middle, with the disc on the axis. The user asked for
  the T, and for the side edge rather than the door's hole. Real look: black bar (rounded long
  edges) on a black plate, silver key cylinder.
- **Grip: sideways, across the 22 mm bar.** The real 2FG7 has its fingers **inwards** (an earlier
  belief that they were outwards was wrong). But the server is configured for outwards, so it
  reports the gap **+ 33.9 mm** (`gripper_reading_offset_mm`). The sim does the same (no range
  swapping any more). Fingertips are 160 mm from the flange (`gripper_tips_mm`;
  `TCP_Z` = 0.154). The finger direction in `tool_pose` is right: the slot's own script had
  turned it 90°, and wrist 3 +90° undid that.
- **Reach and arm shape.** The far look is slanted 30° (`far_view`, 45 cm): square is out of
  reach there. The near look is **square** at 18 cm (`near_look`, `NEAR_SQUARE`); 22 cm was out
  of the robot's reach. Where 18 cm is out of reach too, it is slanted at 30 cm. The gripper
  holds the knob **square**: `APPROACH` = 2° (was 10°). Not 0°, because exactly square the swing
  takes J5 through 0 and the forearm comes 1.1 cm from wrist 2 at 80° (2° keeps 1.8 cm). It goes
  in straight along the axis; at the CAD cabinet that is beyond full stretch, so it slides onto
  the bar from 15 cm below (`SLIDE`, `Plan.how`). At the as-found cabinet everything is straight.
  With the rounded edges, `grip_mm()` = (W − D)·cos θ + D ≈ 22 mm (robot: 21.8). The server
  reads `reading_mm()` ≈ 55.9, tolerance ±1.5. The fingertips stop `GRIP_SHORT` = 1.5 mm short
  of the bar's back (5 mm left only 3 mm of pad on the bar square: the sim's least). The seeds
  are the robot's own joints: `GRIP_SEED` (real grip) and `FAR_SEED` (real far look). Without
  MoveIt the arm turns joint 4 at home first (`wrist_first`).
- **Depth by touch** (`touch`). The square look can't see the knob's depth and the D455 has
  none at 18 cm: it came from ICP's plane, and 5 mm off the fingers closed on nothing. Going in
  along the axis, the closed fingers feel the key cylinder's face (slow, ~3 mm/s, stop at 8 N: under
  the 18 N that slides the knob in; back off
  slowly in one watched motion until under 4 N), then out, open, grip at that depth. Not when sliding up from
  below (the CAD cabinet position): there the depth is the plane's.
- **Sideways by touch, centred by the gap** (`grasp`, `in_reach`). On 10.12. the looks were
  17 mm off across the bar. The steps:
  1. The fingers go in **open** first (37 mm against the 22 mm bar: ±7.5 mm caught). If a finger
     lands on the bar's front, the arm backs out and tries again ±15 mm, then ±30 mm beside.
     With the knob nearer than the plane, the open fingers meet the door's edge instead
     (~20 mm deeper). A block more than 10 mm deeper than another one is that edge, so that
     position is the centred one (`EDGE_DEEPER`). A depth limit can't tell them apart within
     ICP's ±10 mm.
  2. Once nothing is in the way, the **closed** touch takes the depth. It comes second because
     more than ~13 mm off, the 16 mm closed fingers hit the bar's rounded edge: a wrong depth,
     and in the sim the push turned the knob past unlock.
  3. In: fast to 5 mm short of the face, then slow, stopped at 12 N (was 82 N at full speed).
  4. Close. The 2FG7's fingers are coupled, so off-centre by e it reads bar + 2|e|, and the force
     on the tool points to the bar's side. If the reading is > 1.5 mm too wide: open, move over
     by half the excess towards the force (> 10 N), and close again (up to 3 times).
  5. The grip's position sets the turn's axis.

  Where there is no plan at all for the look's position, the search starts at the nearest
  offset that has one. Where only the slide from below reaches, that is used, with no search
  (the CAD's cabinet position needs it). The torque at the touch was tried as a side hint and dropped: a 6 mm lever
  gives ~0.1 N·m (0.04 measured in the sim, wrong sign), below what the UR measures well.
- **Turn.** It turns clockwise only (`TURN` = −15° max, about `n`). One continuous path at
  0.05 rad/s, watched; it stops at the end stop, then eases off 1.5°. Held square, the end stop
  is torque about the knob's axis, not force. Only the component about `n` (the latch pop gives
  ~3.7 N·m across it), and its rise above the **trend** fitted over the turn's 1–4° (`EndStop`):
  turning about an axis 1° off (ICP's yaw) adds ~1 N·m per degree in the rigid sim, which a fixed
  limit took for the end stop. Stops 1.5 N·m above the line (`TURN_TORQUE`, a guess: check on
  the robot), on a 50 N force rise, or 4.5 N·m before the line is known. Under 7° turned, it
  stops. Sim: it unlocks at −8°, the end stop is −10°, counter-clockwise is blocked at +0.5°;
  the task turns ~9.0–10°.
- **Door.** It opens in 5° chunks (`CHUNK_DEG`; the first 2°), each planned from the current
  joints (`arc`): waypoints every 0.25°, refined until no joint moves > 1° between two (near 45°
  the wrist passes its singularity: J5 ≈ 1–2.5°, 135 waypoints; J4/J6 half a turn by 80°, as on
  the robot). The door's angle is measured from the flange's turn about the hinge since the
  grip (`door_deg`).
- **Timed motions** (`_timing`). Every path is one `run_trajectory`: along its length, from rest
  up to the speed at 0.5 rad/s² and back to rest, sampled every 20 ms, split under 60 s.
  `move_path` without a blend stops at every waypoint: the door 0 → 90° goes from 150 s to 51 s
  of robot time, the turn from 5.7 to 2.6 s, the way in from 4.3 to 2.5 s. On the robot it
  needs the **speed slider at 100 %**; `--scale` slows it through the times. Watched as before
  (`wait=False`, `stop()`). The planning compute (~30 s for the whole task's check, Python IK
  with finite differences) is the next thing to speed up: a coarser check step was slower.
- Each move is `_watched`: a 70 N force change (changes only: the estimate
  drifts with payload 0), a safety status other than NORMAL, a failed motion. It is done only
  once the server was seen busy with it or the arm is at its end: the server checks a long path
  first (seconds) and `/api/motion` meanwhile still says the last move "arrived" (taken for done,
  the next chunk went from the wrong place: 115 N, grip lost; maybe 10.12.'s "not_started" too).
  After each chunk the grip is checked: −1 mm read means slipping, so it squeezes once with 80 N;
  lost means let go, back out, stop.
- **Hinge from the force** (`HingeFit`, `probe`). After the first 2° the knob is moved 0.2 mm
  out along u (hinge → knob; doubled to 2 mm until 8 N; never in: that pushes the knob into the
  door) to measure the door's stiffness. After each
  chunk, the radial force change since shut over that stiffness = how far off the door's arc the
  knob was (`g·d`, g = u(a) − u₀); a least-squares fit over all chunks, held to ICP's hinge
  (σ 10 mm vs force σ 5 N), moves the hinge for the next chunk. A force stop while opening is
  one more measurement: refit and go on (3 in a row at most). > 3 cm from ICP: stop. Near shut
  only the error across the door shows (and only it matters there); the rest by ~30°.
- **Never press the knob in** (11.12., data_1.zip). The knob has axial play: it slides into
  the door at ~18 N, and pushed in too far the lock is keyed (the user: only a key opens it).
  u, the knob's radius from the hinge, *is* its axis. The real fit failed because of it: in
  open3 the radial force read +13.7, +19.4, +19.2, +17.8 N at 6/11/16/21° (on the tool,
  outwards = pressing in) while the fit moved the hinge 0.9 → 6.6 → 10.4 → 19.9 mm, then 34 mm
  at 26°, over `HINGE_MAX`: a force pinned at the slide's friction, read as a growing arc error.
  The live probe saw the same (±0.2 mm: 20.6 / 25.8 N; ±0.4: 9.6 / 24.3: the inward side capped).
  Now `Pressing` stops a chunk at 8 N pressing in and `ease_out` draws the knob back out; the
  arc is aimed 4 N outwards (`PULL`); the probe moves outward only; the touch is ~3 mm/s and
  stops at 8 N (a 12 N stop at 16 mm/s pushed the sim's knob 1.6–3.7 mm in: keyed).
- **Workflow** (`make knob-workflow`, 14.12., sim only so far; docs/mujoco.md): the face from
  ICP (default, untuned) or `--aruco` (a marker); then the grasp straight from the search. Sim at 11.12.'s cabinet: knob within 0.1 mm, turn within 0.3°,
  door to 90° at the true cabinet's forces. Decisions: the camera (not the flange's axis) on
  the marker's normal (the fingers hid it); the normal made horizontal (0.18° of tilt leaned the
  hinge: 70 N at 48°); square at 30 cm (35 out of reach); the knob detector's size check fixed
  for off-centre discs.
- **How good ICP is** (`make icp-check`, `make icp-view`: RViz, 11.12.'s pose2/pose3 against
  the cabinet the knob was gripped at). Each fit is repeatable (rms 2–2.4 mm) but the knob comes
  out 53 mm off merged (depth +9, across the bar +51, up +9), 74 mm pose2 alone, 55 mm pose3.
  In RViz the measured depth sits on the fitted cabinet, not on the actual one: ICP fits the
  cloud; the cloud (camera: hand-eye or depth) or the CAD's knob position on the door is off.
  Neither capture sees the knob's side face, so they can't tell which. A 5.5 cm circle round
  the merged fit's knob holds the real one (8 cm for any pose / start); a second ICP solution
  (2 of 6 random starts, same rms) is 4 cm off in depth.
- **Hinge sweep** (`knob_sweep --hinge`, rate 4, docs/mujoco.md): the hinge ±15 mm off in
  either direction or both, and 30 mm out of the front: open to 90°, the knob ≤ 0.26 mm in,
  never keyed; 30 mm towards the knob stops at `HINGE_MAX`. The old estimator did the same in
  the clean sim except at 0 / +30 (72 N, knob 1.2 mm in).
- **Replaying 11.12. in the sim** (`mujoco_cell.replay`, turn15b → open3 → open5, the placed
  cabinet 57.1/33.6 mm, −1.6°, up 5.1). The turn replays well: the knob to −10.1°, unlocked,
  forces of a few N like the robot's. The door doesn't: with the CAD hinge the robot's joints
  pull the sim's knob out (up to −70 N by 21°), where the robot read +18 N pressing. A 5×5 grid
  of hinge offsets (±30 mm, door frame) matched no better than 24 N rms. The robot's radial
  force rises to 33–45 N at 30–45° (above what the knob's friction allows) and the z force
  drifted −40 N over the same swing (`payload_kg` 0): past ~20° the estimate's drift is as big
  as the signal. So the replay can't tell the real hinge; set the payload before trusting the
  force past 20°.
- **ICP error tolerance** (`make knob-sweep`, sim, the cabinet as on 10.12., the task told it
  off; see docs/mujoco.md for the table): with the correction, ±1 cm in x or y and ±1° yaw open
  to 90°; without, 1 cm fails (force stop at 45–55°). ±2° yaw fails at the turn in the rigid sim
  (the torque about a 2° wrong axis grows faster than linear). Real tolerance depends on the
  grip's real compliance.
- **Force through the swing** (sim, as-found, largest per chunk): 10° approach with 0.5°/2°
  waypoints 23 N mean, 36 max; 2° with 0.5°/2° 20/34; 2° with 0.25°/1° 6/13 (used); 0.1°/0.5°
  4/13. The joint-linear path between waypoints, not the tilt, is most of it. On the robot,
  hinge/axis position errors and the payload drift will add to it.
- **MoveIt** plans the free moves: home, both looks, in front of the knob (`pre`, 8 cm), home
  with the door open. Its scene has the door without the CAD's rocker, the lock box, the 2FG7 +
  D455 on tool0 (tips 160 mm), and a ceiling at 1.58 m (the server's limit is 1.6 m). The
  contact moves are checked by `make knob-plan`: cell ≥ 1.5 cm, fingertips ≥ 1 cm off the door
  (measured 1.5 cm), arm self ≥ 1.5 cm (1.8 cm at least).
- **Sim physics.** The arm keeps its velocity after each frame; at 0, `tcp_force` read ~45 N of
  weld damping on a door moving at 3°/s, hidden by the old stops. Door chunks now peak at
  4–13 N with no error. The grip is a MuJoCo weld (`eq "grip"`), made only if the bar is really
  between the fingers and centred within 1 mm (`TWOFG_CENTRED`). Further off, the reading is the
  bar + 2|e|, nothing is welded, and `tcp_force` adds the grip force towards the bar.
  `eye_error` puts a hand-eye error into the reported extrinsics (`--eye`: the looks off
  sideways); while it holds, the fingers' own contacts are off (they fought the weld:
  40–58 N). The sim reports `tcp_force` (weld + tool contacts, base frame, on the tool: the
  weld's sign was the knob's until the probe showed it). The door gives 15 N/mm square to its
  hinge (`DOOR_PLAY_STIFF`, a guess: rigid, 0.1 mm off its arc pulled 80 N). Mid-phase is off in
  the 2FG7 cell: `set_fingers` moves geoms outside their compiled boxes, and closed fingers went
  through the knob. The key cylinder is solid (the touch meets it). A knob "wobble" (spring
  hinges across its axis) was tried and dropped: it lost the grip at the wrist singularity. The grip
  slips when the pull along the fingers exceeds 2 × `TWOFG_PAD_MU` (1.0, a guess) × the grip
  force: the weld goes, grip_detected is False and the reading drops 1.5 mm. The kinematic arm is
  moved smoothly through each frame at its velocity: jumping once a frame at rate 6 jolted the
  held knob and made it slip.
- **Camera.** The hand-eye of 10.12. is `world.T_FLANGE_CAM` and
  `cabinet.CALIBRATED_T_FLANGE_CAM` (the 8.12. one was 7.8° off). `door_cell.json` was
  regenerated for the D455's new mount.
- **Sideways sweep** (`knob_sweep --eye`, 0 to ±22 mm): 10/11 open to 90°, gripped within
  0.1 mm, chunk peaks 12–19 N. At +22, only the slide from below reaches the look's knob, and
  that way has no search: it stops at 36 N. ICP grid with the correction, rerun with it: 13/17 as before
  (yaw ±2° is still the limit).
- **Numbers in the cell** (as-found cabinet, no MoveIt, no error, timed motions): touch −0.4 mm,
  read 55.9 mm, turned ~9.4°, stiffness 14.8 N/mm, hinge moved < 1 mm, door to 90.0°, 4–10 N per
  chunk (the robot, with stops at every waypoint: 11–54 N). MoveIt not rerun since the touch and
  the hinge fit.
- **ROS image** needs `python3-opencv` (`docker/ros2.Dockerfile`; `make ros-setup`).
- **ROS image is Humble** (14.12.; Ubuntu 22.04, Python 3.10, numpy 1.21, OpenCV 4.5.4): MoveIt
  plans and hw_bridge executes on SimHardware. Under Pillow 9.0 depth PNGs load as int32 (same
  values); `test_capture_poses` / `test_sim_hw` would fail on that in the image (they run on the host).

## Open items / before the robot

- **14.12. slot, from its data (`dataaaa.zip`, analysed 15.12.):**
  - The slot's fixes were on the hardware PC only. **Brought here (15.12.):** `_timing` splitting
    a long single move (HTTP 422), the end held 0.3 s ("stalled"; the ROS bridge too), the
    gripper's offset from the server's range, the grip by the width. **Not yet:** the marker
    masked white (`knob_workflow.masked`), the scratch scripts' GRIP_DEPTH +5 mm (the plate grip
    already goes about that deep; the closed-touch fallback would need it) and TURN 30 (with a
    deep grip the end stop was at -11.5 deg: 15 suffices). EASE 0 and GRIP_FORCE 80: brought here
    (15.12.); held at the end stop, run with `--bug-fixes` (the ~44 N strain as the baseline).
  - `f_shut` is taken holding the knob at its end stop: ~35-45 N off once the latch lets go.
    (The reading just after the grip, before the turn, is ~27 N off too: only one with the
    door moving is clean.)
  - Each chunk's arc is planned from `t_shut` about the refitted hinge, not from the gripper:
    continue1's 86 N spike was the first waypoint 4.4 mm towards the hinge.
  - **Both fixed behind `--bug-fixes`** (knob.py, knob_workflow, latch_workflow; default: as
    before): the baseline taken again after the first chunk (2 deg), all but the radial strain
    the arc can have built by then (stiffness x |u - u0| x HINGE_SIGMA: < 1 N on the robot's
    2-3 N/mm door); each chunk from the gripper's pose, the gap to the planned arc (position
    and turn) taken up over the chunk; HingeFit then measures the arm's place off ICP's arc
    (`add(..., at=)`). Sim, 14.12.'s load put back (+44 N, gone once the door moves; EASE 0):
    as before it stops "hinge 31 mm from ICP" with the knob pushed 6 mm in (keyed); with the
    flag to 90 deg, no force stop (test_the_end_stops_load_...). Without that load the flag
    changes little (the singularity chunk's peak varies 41-72 N with sub-mm hinge changes).
    Keeping the whole radial change (sim: 72 N, 2 stops) or none (the stiff sim door's real
    strain taken out: 70 N) were worse.
  - Found on the way, not fixed: `open_deg` 60 fails the up-front plan ("off the knob: the arm
    would flip"), 90 doesn't.
  - The force at 49-54 deg and the protective stop were real: radial to the door (tangential
    <= 6 N), 73 N still with the fingers open, gone on backing off. The arm turned about a
    hinge ~9 mm off the door's (the grip point's circle: centre (112, -1316) mm, r 604.6). Not
    the singularity: keep the force limit on.
  - Our nominal FK is 1.5-3.5 mm off the controller's `tcp_posture` (vision uses the latter).
  - Plate touch (now the grip's depth): `FACE_ABOVE_PLATE` (knob.yaml's disc_height_mm - 3 mm)
    is a GUESS; the 14.12. open fingers went 22 mm past the face and met nothing. Measure the
    disc's face above the plate before the next slot.

- **D455 depth reads ~6 % long at 0.7 m** (14.12. live captures, `side_plane`): a 76 mm ArUco
  from colour alone sits 26-29 mm in front of the depth plane in all three views, and with
  76 mm its centre agrees across views to 2 mm (the depth's knob drifts 13 mm). Plane
  orientation from depth agrees with the ArUco to ~2 deg. `side_plane` does not correct the
  scale (accepted for now): its knob is ~4 cm off along the face's normal and sideways.
- **The latch on the table (sim only).** Its mounting (profile height, where along the door,
  the 30 mm overlap with the door's lower edge), its springs and its magnet are GUESSes
  (`world.BASE_LATCH_*`); `latch_workflow.LATCH_AT` is where the sim has it. Measure them. On the
  robot, the camera can't get nearer the marker than ~0.8 m (the TCP stays above z = 0.05 m), so
  the marker fit relies on the latch being upright and on the depth. Next steps after "TCP square
  to the door's inner face": to come.

- **ICP for the workflow's face** (the default) now merges the depth from 14.12.'s live1-3
  (`knob_workflow.ICP_POSES`). Sim: within 0.5 mm at the CAD's and 11.12.'s cabinets. Untried in
  the workflow on the robot: run `make knob-workflow WORKFLOW_ARGS="--find-only --scale 0.1"`
  first and compare ICP's CAD (pink) with the cloud in RViz. The D455's ~6 % long depth (above)
  may shift it; the 20 cm search and the touch cover a few cm. On 11.12. pose3 alone put the
  knob 55 mm off.
- **The door opens in steps** (a stop per chunk: the force read still, the hinge refitted, the
  next chunk planned). Smoother, proposed: bigger chunks once the hinge fit settles, and the
  latch's 1 deg chunks as one watched path.
- **ArUco workflow on the robot, untried.** `--aruco --find-only` at 10 % first; check that pose3 sees
  the marker (the readout and `/workflow/camera`), that the knob is found (two looks agree), and
  `knob_from_cad_mm` / `cabinet` in the log against 11.12.'s grip (`0.0571 0.0336 -1.594`).
  Undistortion uses OpenCV's model for the D455's `inverse_brown_conrady`: check the marker's
  centre against the depth where it is ≥ 0.4 m away.

- **Camera or CAD?** In the slot, with the cabinet where the knob is gripped (or the day's
  placement in `--cabinet`), run `make d455-view URL=http://localhost:8080 D455_ARGS="--cabinet
  DX DY YAW UP --save-to data/captures/<that day's capture folder>"` and move the arm (pendant
  or freedrive) until the readout says the side face is seen (≥ 0.4 m away: the task's far
  look, 0.45 m and 30° off square, sees it in the sim). "knob in the depth: … mm across, … up"
  is where the depth shows the knob against where the pose puts it: ~0 means the camera is
  right and ICP's 5 cm is the CAD's knob position on the door (correct `AXIS_DOOR`); ~5 cm
  means the camera (hand-eye / depth) is off. Enter saves 3 frames (`live1`, ...) for
  `make icp-check ICP_ARGS="<folder> --poses pose2 pose3 live1 --actual ..."`.

- **The force drift** (`Drift`, `knob-drift`): measured in free air 9 cm out of the knob's
  path, the arm's pose a little off the one holding the knob; untried on the robot.
- **Ask / measure on the lock:** how far the knob goes in before it is keyed (`KNOB_KEYED`,
  3 mm, a guess) and its travel (`KNOB_TRAVEL`, 6 mm). Was the lock keyed after 11.12.?
- **On the robot, untried: `Pressing` and `ease_out`.** At 10 %, log `pressed_n` and
  `eased_mm`. With `payload_kg` 0 the drift may trip it (the radial force read 33–45 N at
  30–45° in open5): set the payload first. A stop eases the knob *out*, the safe way.

- **Measure** and put in `knob.yaml`:
  - the bar's thickness (8 mm is derived from the grip reading) and length (55, a guess);
  - `disc_height_mm` (24, a guess): it sets the distance along the camera's ray.
- **The 17 mm sideways error** of the vision on the robot (base −y, even after the depth
  correction): the hand-eye or the D455's depth? The grip now finds the knob by touch (rehearsed
  with `--eye`), but measure where the knob really is on the door anyway.
- **On the robot, untried: the sideways search and centring.** At 10 %:
  - Check that the real 2FG7 stops both fingers when one meets the bar off-centre (assumed,
    from 10.12.'s 53.2 mm read and 25 N sideways). Its reading then gives the offset.
  - Check that an open finger landing on the bar's front stops at `GRASP_FORCE` (12 N) with no
    harm.
  - Log `grip_shift_mm` and `grip_mm` from the task's output.
- **Grip slip past ~70°** (real, with 40 N). The task now grips with 60 N and squeezes with 80
  once. If it still slips: let go at ~60° and push the door the rest with the gripper's side.
  That is not built.
- Ask the organisers to set the payload (~1.3 kg) and, if they will, the 2FG7's range for
  fingers inwards. Then set `gripper_reading_offset_mm: 0`.
- The real run's scripts (`data/session_20261210/scripts/`) had working pieces now in the task:
  `door_open_adaptive.py`, `knob_turn_cw.py`.
- The live RViz view adds two `rgbd` requests a second on the server: `--live-hz 0` in the slot
  if that matters.
- The pads' friction and the lock's unlock angle in the sim are guesses.
- **On the robot, untried:** the touch (start at 10 %: the closed fingers push the knob at
  up to 8 N; `TOUCH_FORCE` against the real noise, ~1–4 N at rest), the probe (0.2–2 mm out while
  holding the door) and the hinge correction. Log `radial_n`, `stiffness_n_mm`, `hinge_mm`,
  `touch_mm` from the task's output. With `payload_kg` 0 the force drifts ~30 N in slow moves:
  that goes straight into the hinge fit (`FORCE_SIGMA` 5 N assumes less): set the payload.
- **Square on the robot, untried:** the 18 cm square near look, the 2° approach and the slide
  from below (only used where straight-in is out of reach) at 10 %, then 50 %. `TURN_TORQUE`
  (1.5 N·m about the axis) is a sim value: log the torque about `n` in the turn and set it.
  The door's 0.25° waypoints make ~4x more points than before: check the server takes them.

## The suction door task (earlier on this branch)

Working in the cell, with MoveIt (`make door-moveit`) and checked over 486 cabinet poses
(`make door-plan DOOR_PLAN_ARGS=--range`). `make locate` tests the localisation on the robot from a
teleoped pose; `--planar` fits from close to the door, and `--intake` finds the cabinet by its round
intake. Frame collection: `make collect`, `collect-moving`, `sweep`. See `docs/mujoco.md` "The
door" and `CHANGELOG.md`.
