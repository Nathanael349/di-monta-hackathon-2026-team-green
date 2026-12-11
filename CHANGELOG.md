# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

- `make capture` (`team_solution/capture_poses.py`): the arm goes to pose1 and pose2 of slot 10.12.
  and records the wrist D455's colour + depth at each, replayable with `locate --replay`.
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
