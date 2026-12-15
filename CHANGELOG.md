# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

- Knob workflow, 15.12. slot: `python -m team_solution.knob_workflow` now reads robot.yaml's
  marker; the search centred on the knob (`aruco.knob_below_mm`); the ring model after the centre
  detector (`vision/center_detector/ring.py`); no marker mask with the net; `knob.BAR_UPRIGHT`;
  `knob.touch` / `knob.depth_offset_mm` (grip without touches); `PUSH_STOP` 20 N, `RETRIES` 10;
  `config/workflow_native.rviz` for RViz without Docker.
- `make capture-view`: the recorded captures (default 14.12.'s live1-3) and ICP's fit in RViz
  without MoveIt (`capture_view`, `config/capture.rviz`): the arm at one capture's joints, each
  capture's depth coloured, the fitted plane + normal, the knob area, the depth-only RANSAC plane
  (cyan) with per-pixel normals. ICP's plane vs the marker (side 76 mm): 1.5 deg, 7 mm.
- `docs/demo.md`: what to run on demo day (capture view, latch sim, the knob in the sim and on
  the robot, the flags to try, robot.yaml's values).
- `team_solution/robot.yaml`: what to change at the robot without code (gripper open gap,
  forces, reading offset; the knob's turn, ease, end stop, face above the plate; the force
  limit; the ArUco marker: robot's id 7, 93 mm; speed scale, open angle, `--bug-fixes` on).
  Read by knob_workflow and latch_workflow (and the RViz node) unless the server is one
  of our sims; logged at the start; typos stop the run. `--params FILE|none`, `--no-bug-fixes`.
- Knob: held at its end stop, not eased off (`knob.EASE` 0: 11.12. easing off let the latch
  catch again; every 14.12. run that opened held it), and gripped with 80 N (`GRIP_FORCE`, the
  server's most: 80 held to 44 deg on 14.12., 40 slipped on 10.12.). Held at the end stop, the
  robot reads ~44 N of strain: run with `--bug-fixes`.
- The 14.12. slot's robot fixes, from the hardware PC: each timed motion holds its last point
  0.3 s (`knob.TRAJ_HOLD`; also the ROS bridge's and MoveIt's trajectories: without it every move
  read "failed stalled"), a long single move goes in pieces (home at 10 %: over 60 s, HTTP 422).
  The 2FG7's reading offset comes from the server's range (`knob.reading_from`: 0 on the robot's
  since 14.12., 33.9 on the sim's); knob.yaml has the real open gap (`gripper_open_gap_mm` 37.1)
  instead of the offset. The grip is judged by the width (`knob.HELD_MM` 18), not
  `grip_detected` (False while it held the bar).
- Latch sim: the nut and module jobs after the latch (`team_solution/module_jobs.py`, ported
  from the team cell model's `sim_run.py`). The door's pose comes from ICP's hinge and the latch
  marker's plane (sim: angle within 0.3 deg, nut seat within 1.4 mm). Nut: the screw remover from
  the table, 8 turns, tool put back. Module: the fork clipped on from its stand, hooks into the
  hole, bottom swung out 22.5 deg, lifted off, laid on the bench (6 mm from its spot), fork back.
  The grips, the clip and the thread are ideal sim rules (`team_parts.TeamTools`); the module is
  now its own 7.5 kg body on the door. `--no-jobs` stops at the door's face. Geometry shared in
  `team_solution/door_module.py`.
- `--bug-fixes` (knob, knob_workflow, latch_workflow; off by default): 14.12.'s two door bugs.
  The force's baseline is taken again once the door moves (not with the knob held at its end
  stop: ~44 N off on the robot, which moved the hinge fit 31 mm), and each chunk of the arc
  starts where the gripper is (no jump: the 86 N spike). Sim with 14.12.'s load: as before it
  stops at the hinge guard with the knob pushed in; with the flag, 90 deg without a force stop.
  To watch: `make mujoco-knob MUJOCO_ARGS="--as-found --told -0.005 0.010 1 --end-stop-load
  --bug-fixes"` (`knob_demo`'s new `--end-stop-load`, `--bug-fixes`).
- Knob grip: the depth from the lock's plate, not the knob's face. The open fingers, astride
  the bar, go in until their tips meet the plate; the disc's face is `knob.FACE_ABOVE_PLATE`
  in front of it. The knob is no longer pressed (14.12.: it has play along its axis, and the
  run that held to 44 deg didn't touch it). The closed touch on the disc stays as the fallback:
  no plate met, or the grip after the plate not on the bar. Sim: the same depth as the closed
  touch within 0.4 mm, the knob pressed in 0.01 mm (0.23 before); the workflow (`--aruco`) to
  90 deg.
- Latch sim: the team cell model's parts (`team_green_mujoco_sim`, 14.12.) in
  `mujoco_cell/team_parts.py`. On the door's inner side: the sensor module (the scan, leaning
  4 deg), its tube, holder and knuckles, the ledges, the stud and nut, the lock's cam. On the
  arm: the quick changer under the 2FG7. On the robot's table: the printed screw remover (the
  tool that takes the nut off) and a spare fork, as free bodies. All on by default in `make latch-sim`
  (`--no-team-parts` turns them off); the workflow still runs to the end. The fork and the nut
  runner only with `--arm-tools fork nut_runner`, as looks: the fork's ring hides the knob from
  the D455.
- IK (`geometry.ik`) 6.6x faster: its Jacobian is exact, from one FK pass (`_chain`), not
  finite differences (7 FKs a step). The same solutions (within 4e-6 rad on 1500 poses). The
  knob workflow's stop before the way onto the knob: 40 s -> 5 s; the door's chunk past the
  wrist's singularity (~47-52 deg) plans in 8 s, not ~60. Its ~21 s of motion stays: the wrist
  swings round there while the door hardly moves.
- RViz workflow view: the text labels are on their own topic (`/workflow/labels`), off by
  default (*Labels* in RViz). A look's depth is shown only within 1 m of the camera: the face is
  nearer than the D455 reads, so what it showed was the floor beyond, far off the arm.
- The ROS image is ROS 2 Humble (Ubuntu 22.04, Python 3.10), not Jazzy: `team-green/ros2:humble`
  (`make ros-setup`, then `make ros-clean ros-build`). The OMPL pipeline config is in Humble's
  format (`planning_plugin`, the adapters in one string; no start-state fixing, as before).
  Nodes stay on this PC by `ROS_LOCALHOST_ONLY=1`. `ROS_BASE=osrf/ros:humble-desktop` builds on
  that image if it's already there.
- Fix: RViz drew the workflow's paths, knob, hinge and depth turned 180° about z from the arm.
  `knob_workflow`, `d455_view` and `fit_view` published in `base_link`, but our poses are in the
  controller's Base (the URDF's `base`). They now publish in `base`, and a path's end lies on the
  model's TCP. The path lines are twice as thick. The TCP is a red sphere (`/workflow/tcp`).
  The floating step and log text is gone (the steps go to the terminal); labels are short and
  sit at what they name.
- ICP for the knob's side face now uses the depth from 14.12.'s capture poses live1, live2 and
  live3, merged (`knob_workflow.ICP_POSES`), on the robot and in the sim. `--aruco` still looks
  from pose3 (then pose2). Sim, the CAD's cabinet: within 0.5 mm, the knob within 0.3 mm.
- Fix: the knob workflow stood still for minutes after ICP (3.5 min in the CAD's cell) while
  `square_views` tried the full IK (~6 s each) on every square look out of reach. A short IK
  (300 iterations) now screens them first, and the full IK only runs on those that pass.
- RViz shows the whole workflow (`make knob-workflow`, and in the sim `make latch-sim-rviz`):
  - the coloured depth cloud (`/workflow/cloud`: ICP's frames and the last look);
  - the cabinet's CAD where ICP fits it (as `make icp-view`);
  - the rough knob before the search, with its 20 cm circle, then the knob found;
  - while the door opens, the hinge where the force puts it and the knob's way on about it,
    updated each chunk (`open_by_knob(fitted=...)`, off by default).

  `knob_workflow --latch` runs `latch_workflow` and shows the door's inner face too;
  `latch_demo --serve` runs the latch cell alone. The knob's face is still from ICP unless
  `--aruco` is given.
- `latch_workflow` feels the latch in the force: `LatchFeel` reads the force holding the door
  back as it opens (1° chunks from 80°). A rise of 10 N over its trend means the door is on the
  latch, the fall means it is past, and the opening ends 1° later (sim: met at 100.0°, let go at
  102.6°). `open_by_knob(watch=...)` is optional and off by default. `--out` saves the force
  curve, `--no-feel` opens to 103° instead.
- `make latch-sim`: the whole workflow in MuJoCo with our latch on the robot's table
  (`models/base_latch/`, di.monta_01-005, on the side face of a profile). The knob workflow
  opens the door to 103°: its lower edge pushes the block down over its angled face, and the
  block springs up behind it. The door is eased back onto the block (25 N), the magnet holds it
  and the bracket turns flat to it. Then the latch's ArUco marker (id 1, 35 mm,
  `docs/latch_aruco_marker.pdf`) gives the door's inner face, and the TCP goes square to it,
  10 cm off. In the cell: caught at 99.75°, the face 0.26° and 0.3 mm from the truth
  (`team_solution/latch_workflow.py`, `mujoco_cell/latch_demo.py`). The robot's knob workflow is
  unchanged. `open_by_knob`/`knob_workflow.run` take an optional `back_deg` (default off), and
  `marker_pdf` takes an optional placement note.
- `make side-plane` (`team_solution/side_plane.py`): the arm to the 14.12. live poses, RGB-D at each,
  the knob's side face as a plane (2 mm rms) and a rough knob on it (+-1 cm), searched round
  the ArUco marker or, without one (`--no-aruco`), round ICP's knob; blobs not the knob's size
  are rejected; an ArUco check of the depth;
  `--replay` without the robot. `make side-plane-view`: the result in RViz with the arm (`plane_view`).
- On the robot the knob's key cylinder is found by Rahul's centre detector (`feat/center-detector`,
  the 11.12. model) instead of OpenCV's circle: `team_solution/knob_net.py` runs its ONNX export
  (`team_solution/models/knob_centre.onnx`, 45 MB) with OpenCV's DNN module, no PyTorch. On the
  robot's 10.12. frames it lands 1.1 and 1.4 mm from where the grip followed. `--detector
  auto|net|opencv` (`knob`, `knob_workflow`): auto is the net on the robot, OpenCV in the sim (the
  net doesn't know the sim's plain disc). The YOLO model of `feat/vision_model` found no knob in
  the robot's frames (trained on 15 phone photos) and isn't used.
- `make knob-workflow URL=...`: the whole knob task in one command (`team_solution.knob_workflow`),
  shown in RViz (step, face, knob, hinge, each motion's path, the camera's looks). The knob's
  side face from ICP at pose3 (default; needs tuning on real data), or with `--aruco` from a
  marker on the knob's edge (from pose3, else pose2). Square to the face, wrist 3 turns 45° at a
  time until two looks of the knob agree, the cabinet is placed from the face and the knob, and
  it grasps straight from there (no home, far or near look again; `--near-look` adds the near
  one), turns and opens. `--find-only` stops after finding the knob.
  `docs/aruco_marker.pdf`: the marker to print (`--marker-pdf`). Sim: `--aruco` on the server.
- `open_by_knob(found=...)`: start from a knob already seen, where the arm is.
- The knob detector's size check holds off the image's middle: the expected radius now counts
  the ray's angle to the optical axis and to the disc (it was 15–20 % small at 30° off-centre).
  `look`/`detect`/`annotate` take `roi`.
- `make d455-view URL=...`: the wrist D455 live in RViz (coloured depth in the base frame, the
  arm) as you move the arm, with the knob's side face where the cabinet is thought to be and
  how much of it the depth sees, and where the knob shows in the depth. Enter saves frames for
  `icp_check`. It only reads from the server.
- `make icp-check` / `make icp-view`: fit the cabinet to recorded depth captures (each pose and
  merged), print the knob's error against where it really is, and show the depth, the fitted
  and the actual cabinet superimposed in RViz (`fit_view`, `/fit/markers`).
- `make knob-drift` (`--measure-drift FILE`): after the door, the arm sweeps its arc in free air
  and records the force estimate's drift with the pose; `--drift FILE` takes it out of what the
  hinge correction and the pressing watch read.
- The knob task never presses the knob into the door. On the robot (11.12.) the knob slid in
  at ~18 N, and pushed in too far the lock is keyed (only a key opens it). In open3 the radial
  force sat at 14–19 N from 6° to 21° while the hinge fit ran to 34 mm and stopped: the knob was
  sliding, so the force no longer measured the arc's error.
  - Each door chunk is watched for the knob being pressed in (`Pressing`, 8 N). It stops, eases
    the knob back out until the arm pulls (`ease_out`), and refits.
  - The arc is aimed to pull the knob out by 4 N (`PULL`).
  - The stiffness probe moves outward only.
  - The touch is slower (~3 mm/s) and stops at 8 N; the way in stops at 12 N. A 12 N stop at
    16 mm/s slid the sim's knob 1.6–3.7 mm in and keyed the lock.
- The MuJoCo knob slides into the door past 18 N (stick-slip: `KNOB_PUSH`). Pushed past 3 mm
  (a guess), the lock is keyed. `state()["door"]` reports `knob_in_mm` and `keyed`. `--hinge DX
  DZ` puts the door's hinge off the CAD's (server, `knob_demo`, `knob_sweep --hinge`).
- `python -m mujoco_cell.replay`: drive the sim through a recorded run's joints and compare its
  radial force with the robot's.
- The knob task is faster: every path is one timed `run_trajectory`, not a `move_path` that
  stops at each waypoint. On the robot's clock the door 0 → 90° takes 51 s (was 150 s), the turn
  2.6 s (5.7). The touch backs off in one slow watched motion, not ~20 steps. On the robot the
  speed slider must be at 100 % (`--scale` slows it).
- Fixed in the sim: `tcp_force` read the weld's damping (~45 N at 3°/s) because the arm's
  velocity was zeroed after each frame.

- The knob task copes with the cabinet's pose being a little off (ICP's error, the cabinet
  placed by hand): it measures what it can't trust.
  - It touches the knob's face with the fingers closed before gripping: its depth along the
    axis comes from the plane (ICP), and 5 mm off the fingers closed on nothing.
  - It finds the knob sideways by touch when the looks are off (on the robot they were 17 mm
    off). First it goes in with the fingers open; if a finger lands on the bar, it tries 15 mm
    and then 30 mm to either side. Gripped off-centre, the reading (bar + twice the offset) and
    the sideways force tell it how far to move and which way, and it grips again.
    An open touch more than 10 mm deeper than another one met the door's edge, with the bar
    between the fingers: that place is centred (`EDGE_DEEPER`). Where the look's knob can't be
    planned at all, it starts 15 or 30 mm beside it (`in_reach`). `grip_shift_mm` in the
    output says how far off the look was.
  - `make knob-sweep KNOB_SWEEP_ARGS="--eye"`: the looks off sideways in the sim (`--eye`:
    an error in the reported hand-eye).
  - It probes the door's stiffness and corrects the hinge from the radial force as the door
    opens (`HingeFit`); a force stop while opening refits and goes on.
  - The knob's end stop is the torque's rise above the turn's own trend, so an axis a degree off
    no longer reads as the end stop.
  - A watched move is done only once the server has taken it: a long path's "arrived" was the
    last move's, and the next chunk went off from the wrong place.
  - `make knob-sweep`: the task told the cabinet off by mm and degrees, in parallel, with and
    without the hinge correction (`knob_demo --told`, `--no-adapt`).
- Fixed: `geometry.matrix_to_rotvec` near 180° (179.96° came out 72°): the IK sent the arm to a
  square look past the knob.
- The MuJoCo knob cell grips off-centre as the 2FG7 does: more than 1 mm off, it reads the bar
  + twice the offset, doesn't hold, and pushes the tool towards the bar. `eye_error` puts an
  error into the reported hand-eye.
- The MuJoCo knob cell: the door gives (15 N/mm, a guess), the fingers touch the knob (mid-phase
  off: it missed the moved finger geoms), the key cylinder is solid, and `tcp_force` has the
  weld's force on the tool (it had the knob's sign).

- `make capture` (`team_solution/capture_poses.py`): the arm goes to pose1 and pose2 of slot 10.12.
  and records the wrist D455's colour + depth at each, replayable with `locate --replay`.
- The knob task and its MuJoCo cell follow the real cell (slot 10.12., `data/session_20261210`):
  - the lock turns only clockwise, unlocks by ~9° and has an end stop;
  - the bar is 22 mm wide with rounded edges, and the key cylinder is silver on black;
  - the 2FG7's tips are 160 mm out, and the server reports the gap + 33.9 mm (`knob.yaml`);
  - the camera uses the hand-eye of 10.12. (the sim's camera, and `cabinet.CALIBRATED_T_FLANGE_CAM`);
  - the near look is square to the knob at 18 cm (slanted at 30 cm where out of reach).

  The task:
  - holds the knob square (2° off its axis, was 10°), straight in along the axis, or slid up
    the bar from below where that is out of reach;
  - turns the knob to its end stop, watching the force and the torque about its axis, and eases
    off;
  - opens the door in 5° chunks, each planned from where the arm is, with the door's angle
    from the gripper's pose;
  - pulls the door with waypoints every 0.25° (and more where the wrist turns fast near its
    singularity): the force on the knob stays ~6 N on average, 13 N at most, in the sim;
  - watches each move (force change, safety stop, motion status, "not_started");
  - after each chunk checks the grip: it squeezes again once if the knob slips, and lets go
    and stops if the grip is lost.

  The sim reports `tcp_force`, and the grip slips when pulled harder along the fingers than
  their friction holds. `make mujoco-knob MUJOCO_ARGS=--as-found` puts the cabinet where it
  stood. A test runs the detector on the robot's real frames of the knob. In the cell the task
  reads ~55.9 mm at the grip (the robot: 55.7), turns ~9.3°, and opens the door to 90°, also with
  MoveIt.
- The knob's OpenCV detection in RViz (`make knob-moveit`): each look the task acts on
  (`/knob/detection`), the detector live on the wrist camera (`/knob/camera`, `--live-hz`), and
  markers for the CAD's knob and the detected one (`/knob/markers`).
- Open the door by its knob with the OnRobot 2FG7: `make mujoco-knob` (`team_solution/knob.py`).
  The T-handle is on the door's lock-side edge, where the CAD has its knob. The wrist D455 finds
  its white disc with OpenCV (`HoughCircles`, `fitEllipse`), and the ray through that pixel
  meets the edge's plane from the CAD, so no depth is needed: 0.3 mm in the cell, also with the
  knob 2.5 cm off. The knob is a T (the axis through the bar's middle); its sizes are in
  `team_solution/knob.yaml`, for the measured values. The 2FG7, fingers inwards (1–39 mm), grips
  the bar's sides, turns it 90° about its axis, and pulls the door to 90° without letting go.
  MoveIt plans the free moves (`make knob-moveit`, ROS node `knob_task`; the image needs OpenCV: `make ros-setup`), with a ceiling under the server's
  1.6 m limit. `make knob-plan` checks the contact moves. The cell gets the lock and gripper
  with `--knob`.
- `make locate LOCATE_ARGS=--planar`: fits the cabinet from a camera close to the door (0.42 m:
  the knob within 2 mm in the cell): only the turn and horizontal shift, and among fits that
  cover the cloud equally the one least moved from the guess. A start that misses no longer
  stops the search.
- `--viz web` on `make locate` and `make door`: a live 3D view in the browser (Rerun, as in
  ctrl_weld): the arm from its joints, the D455's pose, images and depth cloud, the CAD and the
  fitted cabinet, each stage's cup path, the fit's numbers and the log. `make install-viz`;
  `save:<file.rrd>` records it instead. Optional: without rerun the run goes on unchanged.
- `make locate`: tests the localisation on the robot from wherever the arm was teleoped: the
  cabinet's ICP fit, then (`--near --push`) a refit from close and the knob pushed, every motion
  asked first. It writes an overlay of the fitted CAD on the colour image (green where the
  depth agrees) and can record frames for the desk (`--replay`). ICP can start from a guess
  (`--guess`) or search wider (`--wide`); the hand-eye falls back to our calibration.
- Door task plans its free moves with MoveIt: `make door-moveit` (the ROS node `door_task`)
  plans home, to the knob, to the door's edge and home again around the cell's CAD (cabinet at
  the found pose, door at its angle, table, floor, tool), with 2.5 cm padding; the contact
  moves stay the checked waypoints. Measured with our checker, MoveIt's paths keep 3.6 cm.
  `team_solution/scene.py` builds the scene; `door_cell.json` now holds the table and tool.
- Door task copes with a cabinet away from the CAD: the plan is solved again with each waypoint
  pinned to its twin in the checked plan (same arm shape), `make door-plan
  DOOR_PLAN_ARGS=--range` checks it over moved, turned and leaning cabinets, and the task stops
  before moving if the cabinet is outside that range (`CHECKED`) or the arm shape would change.
  All 486 cabinet poses checked keep 1.7 cm or are refused before moving (27, out of reach).
  The cup now stays level through the swing, and the knob push is pitched 15° (7 mm deep): both
  keep the wrist off its singularity, where a 2° lean threw the cup 36 mm off the arc. The cup
  comes onto and leaves the door's edge on a diagonal (straight out was out of reach at small
  angles), and the door's opening is solved before the knob is pushed. `make mujoco-door
  MUJOCO_ARGS="--cabinet ..."` shows the task with the cabinet moved.
- Door task opens the door in one grip: the cup holds the door's free edge from the pop to the
  latch (or 100°). The plan's stages are checked against the cell and the arm itself
  (`make door-plan`, a test keeps 1.5 cm); this also replaced a fold-in pose that hit the arm.
  The knob push turns the cup 50° off the door, 4.5 mm. The simulation uses the CAD's poses and
  the true door angle; the camera (ICP) is for the robot only, behind `--perceive`.

- Door task perceives: the cabinet's CAD fitted to the D455's depth (ICP, `team_solution/cabinet.py`),
  far and then close to the knob; the door's angle measured after the push and again before the
  cup grips its inside; the door swung about the detected hinge until it latches (Enter on the
  robot, the true angle in MuJoCo) or reaches 100°. MuJoCo: `--cabinet DX DY YAW` moves the
  cabinet off the CAD, `--depth-noise` adds noise. scipy is now a dependency.

- Door task as a hardware client: `team_solution/door.py` (`make door URL=...`) opens the door
  with the server's calls only, from `team_solution/door_cell.json` (measured in the CAD by
  `make door-cell`), on the MuJoCo cell and on the robot alike. `--dry-run`, `--confirm`,
  `--scale` for the first runs on the robot.

- MuJoCo cell: the door hangs on its CAD hinge edge and is latched until its knob is turned
  (top pushed back), then pops ajar; the suction cup grips it. `make mujoco-door` shows the arm unlatch the door and swing it open.

- The cell in MuJoCo (desk only), from CAD: the UR20 (`ur_description`), the table, machine
  and door (`models/`), Schmalz ECBPi suction gripper, D455 with our calibration. It answers
  like the hardware server: `make mujoco`, then `make ros-mujoco` (MoveIt) or `make run URL=http://localhost:8081`. See `docs/mujoco.md`.

- ROS 2 + MoveIt in Docker: `make ros-sim` opens RViz to plan and execute on `SimHardware`;
  `make ros-run` executes through the hardware server (never directly on the robot). See
  `docs/ros_docker.md`. `make test` now ignores a sourced host ROS.

- Rule: new motions run at 10 % → 50 % → 100 % speed, the next step only when it ran as expected.
- Docs: after every power-on of the robot, GUI → gripper row → *Switch on* (the 2FG7 is silent until then).
- Hardware client 1.2.0: the cell's gripper is an OnRobot 2FG7. `hw.gripper("open" | "close" |
  "move", width_mm=..., force_n=...)`, `hw.gripper_state()`; `SimHardware` has the same gripper
  (`part_width_mm` simulates a part).
- Initial template: hardware client, perception / planning / task skeleton, tests, optional CI (started by hand).
