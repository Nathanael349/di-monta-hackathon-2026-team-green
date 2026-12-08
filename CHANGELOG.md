# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

- Cell simulation in MuJoCo (desk only): `scripts/cell_sim.py` runs the whole job with physics;
  the cell geometry is `team_solution/cell_model.py`, every value tagged measured or guessed
  (`docs/model.md`). `make install-sim`, `make mujoco-model` (uses the ROS image), `make latch`.

- ROS 2 + MoveIt in Docker: `make ros-sim` opens RViz to plan and execute on `SimHardware`;
  `make ros-run` executes through the hardware server (never directly on the robot). See
  `docs/ros_docker.md`. `make test` now ignores a sourced host ROS.

- Rule: new motions run at 10 % → 50 % → 100 % speed, the next step only when it ran as expected.
- Docs: after every power-on of the robot, GUI → gripper row → *Switch on* (the 2FG7 is silent until then).
- Hardware client 1.2.0: the cell's gripper is an OnRobot 2FG7. `hw.gripper("open" | "close" |
  "move", width_mm=..., force_n=...)`, `hw.gripper_state()`; `SimHardware` has the same gripper
  (`part_width_mm` simulates a part).
- Initial template: hardware client, perception / planning / task skeleton, tests, optional CI (started by hand).
