# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

- `vision/center_detector`: finds the handle's key cylinder (own model or YOLOE) and the nut (own model)
  in a colour image, with a confidence and a 3D point from depth, to seed the mesh fit. Desk only.
- Rule: new motions run at 10 % → 50 % → 100 % speed, the next step only when it ran as expected.
- Docs: after every power-on of the robot, GUI → gripper row → *Switch on* (the 2FG7 is silent until then).
- Hardware client 1.2.0: the cell's gripper is an OnRobot 2FG7. `hw.gripper("open" | "close" |
  "move", width_mm=..., force_n=...)`, `hw.gripper_state()`; `SimHardware` has the same gripper
  (`part_width_mm` simulates a part).
- Initial template: hardware client, perception / planning / task skeleton, tests, optional CI (started by hand).
