# Changelog

Newest first. One line per change that matters to a teammate or the jury.

## [Unreleased]

- Plan: shorter slots on Tue 8.12. and Fri 11.12. (RS lecture); new times on 15.12. (1 hour per team, Panda presentation). Presentation updated.
- Docs: the day-1 presentation, `docs/presentation.ppsx` (safety briefing, agreement, 3D printing included).
- Rule: new motions run at 10 % → 50 % → 100 % speed, the next step only when it ran as expected.
- Docs: after every power-on of the robot, GUI → gripper row → *Switch on* (the 2FG7 is silent until then).
- Hardware client 1.2.0: the cell's gripper is an OnRobot 2FG7. `hw.gripper("open" | "close" |
  "move", width_mm=..., force_n=...)`, `hw.gripper_state()`; `SimHardware` has the same gripper
  (`part_width_mm` simulates a part).
- Initial template: hardware client, perception / planning / task skeleton, tests, optional CI (started by hand).
