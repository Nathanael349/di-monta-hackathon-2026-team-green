# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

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
