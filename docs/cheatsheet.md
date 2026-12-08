# Cheatsheet — team repo

## Commands

| | own PC | hardware PC (slot) |
|---|---|---|
| set up | `make install` | done by `make slot-start` |
| before every push | `make check` (lint + tests; nothing runs it for you) · `make format` | |
| run the task | `make sim` | `make dry-run`, then `make run` |
| the GUI | — (runs on the hardware PC) | `make gui` (<http://localhost:8080>) |
| with the cell's files | `make sim SIM_ARGS="--points data/points.yaml --replay data/recordings"` | |
| other options | `--hw-config <hardware.yaml>` (its limits) · `--realtime` (moves take their time) | `make run URL=http://…:8080` |

`make hooks` once per clone: lint before every commit. `make update-hw`: the organisers'
newest `hw_client.py` + `sim_hw.py` (never edit those two yourself).

Something the interface lacks? Your side in your repo, then ask the organisers for a generic
call. You get it with `make update-hw` ([guidelines.md §5](guidelines.md)).

## git

```bash
git switch main && git pull
git switch -c feat/<what>        # feat/ fix/ exp/
make check && git push -u origin feat/<what>     # then a merge request into main
```

Commits: `feat: …`, `fix: …`, `test: …`, `docs: …`. A fix made in a slot: commit and push it
**before the slot ends**.

## The `hw` object

```python
from team_solution import geometry as g
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.sim_hw import SimHardware

hw = SimHardware()  # own PC (no server)
hw = HardwareClient("http://localhost:8080")  # hardware PC

hw.joints()  # [6] rad
hw.tcp_posture()  # [x, y, z, rx, ry, rz] m, rad (rotation vector), base frame
hw.state()  # + robot_mode_name, safety_status_name ...
hw.info()  # tcp_offset, limits, camera mount, slot times
hw.move_joints(q, speed=0.3, acc=0.5)  # joint move (rad/s, rad/s²)
hw.move_posture(p)  # joint move to a TCP posture
hw.move_posture(p, linear=True, speed=0.05)  # straight line (m/s)
hw.move_posture(g.relative_posture(hw.tcp_posture(), [0, 0, 0.02], "tool"), linear=True)
#   relative move: frame "base" or "tool"; [dx, dy, dz(, drx, dry, drz)] m, rad
hw.move_path(waypoints, speed=0.5, blend=0.02)  # waypoints, no stop between (blend in m)
hw.run_trajectory(times, positions)  # your timing; starts where the robot is
hw.points()
hw.go_to_point("home")
hw.gripper("close", force_n=40)  # 2FG7: "open" | "close" | "move" (width_mm=50), 33-71 mm
hw.gripper_state()  # width_mm, grip_detected, force_n
hw.stop()
frame = hw.rgbd()
```

All ways to move, with examples: [motion.md](motion.md). Each move returns `{"status": "arrived" | "failed" | "stopped", "reason", "message",
"duration_s", "final_joints", "final_tcp_posture"}`. **Check `status == "arrived"`.**

`HardwareError` (`err.status`, `err.detail`) = refused, nothing moved: `422` joint limit,
workspace box, speed cap, trajectory too fast / not starting at the robot, no IK · `404`
unknown point · `409` busy / robot not ready (hardware PC).

## Limits (the server's, mirrored by `SimHardware`)

| | |
|---|---|
| joint speed / acc | ≤ 1.0 rad/s · ≤ 1.4 rad/s² |
| linear speed / acc | ≤ 0.25 m/s · ≤ 1.2 m/s² |
| TCP workspace (base frame) | x, y ∈ [−1.4, 1.4] m · z ∈ [0.05, 1.6] m |
| trajectory | start within 0.02 rad of the robot · ≤ 60 s · resampled to 50 Hz · on the robot: speed slider at 100 % |
| not checked — yours | accelerations in trajectories, collisions with object, table, robot |

## Camera frame (`hw.rgbd()`)

| key | |
|---|---|
| `color` | H×W×3 uint8, **RGB** |
| `depth` | H×W uint16, aligned to colour · metres = value × `depth_scale` · **0 = no reading** |
| `intrinsics` | colour camera: `fx fy cx cy width height` |
| `joints`, `tcp_posture`, `flange_posture` | the robot at the frame |
| `camera_mount`, `extrinsics` | `wrist` / `static`, 4×4 hand-eye result (`None` = not calibrated) |

Capture only after a move has `arrived`. The D455 sees little closer than ~0.4–0.6 m.

## geometry.py

```python
from team_solution import geometry as g

z = g.depth_at(frame["depth"], frame["depth_scale"], u, v)  # median of valid px, or None
p_cam = g.backproject(u, v, z, frame["intrinsics"])  # m, colour camera frame
p_base = g.camera_to_base(p_cam, frame)  # m, robot base frame
T = g.posture_to_matrix(p)  # 4x4; g.matrix_to_posture(T)
g.fk(q, tcp_offset)  # UR20 nominal FK -> posture
g.ik(posture, seed_q, tcp_offset)  # numerical IK near seed_q, or None
g.relative_posture(p, delta, "base" | "tool")  # p moved by [dx, dy, dz(, drx, dry, drz)]
```

`planning.joint_line_trajectory(q0, q1, v_max, a_max)` → `(times, positions)` ·
`planning.postures_to_joint_trajectory(times, postures, hw.joints(), hw.info()["tcp_offset"])`
→ `(times, positions)` (Cartesian → joint, for `run_trajectory`) ·
`planning.max_joint_speed(times, positions)`. Camera in detail: [camera.md](camera.md).

## Slot checklist

- **Mon 7.12., getting to know the system:** 08:30–10:30 for the organisers, introduction
  10:30–12:30, then a 30-minute break. After it, 45 minutes per team at the robot: blue 13:00–13:45, red 14:00–14:45, green 15:00–15:45.
- **Tue 8.12. to Mon 14.12.,** without the weekend: one slot per team and day, 2 hours on Wed,
  Thu and Mon. Each day the first team moves to the end (table below). Two days are shorter
  because of the RS lecture:
  - **Tue 8.12.:** lecture 12:30–14:00, with 20 minutes there and back, so 12:10–14:20 is blocked:
    red 09:15–10:35, green 10:50–12:10, blue 14:20–15:45.
  - **Fri 11.12.:** lecture 08:30–10:00, set-up 10:02–10:15, then 1 hour 40 per team:
    red 10:15–11:55, green 12:10–13:50, blue 14:05–15:45.
- **Tue 15.12.:** set-up 09:00–09:10, then presentation of the results, 1 hour per team:
  blue 09:10–10:10, red 11:50–12:50, green 13:35–14:35. Between blue and red, the Panda
  presentation 10:30–11:30, with 20 minutes of buffer before and after; lunch 12:50–13:35.
  Then a break, 14:50–15:05 jury evaluation and 15:05–15:45 wrap-up and ceremony.
  From 16:00, open end: presentation by the organisers.

| | slot 1: 09:15–11:15 | slot 2: 11:30–13:30 | slot 3: 13:45–15:45 |
|---|---|---|---|
| Tue 8.12. | red 09:15–10:35 | green 10:50–12:10 | blue 14:20–15:45 |
| Wed 9.12. | green | blue | red |
| Thu 10.12. | blue | red | green |
| Fri 11.12. | red 10:15–11:55 | green 12:10–13:50 | blue 14:05–15:45 |
| Mon 14.12. | green | blue | red |

8.12. to 14.12.: 09:00–09:15 set-up · 15:45–16:00 wrap-up. Slots end on time (the GUI header shows the team and
the minutes left).

- [ ] before, on the up-to-date `main`: `make check` passes, `make sim` runs the whole task, a plan of what to try and record
- [ ] start: one person at the pendant; GUI header `RUNNING / NORMAL`
- [ ] gripper row in the GUI shows a width; `no answer: Switch on?` → press **Switch on**
- [ ] first `make dry-run`, low speed (`speed=` arguments), robot clear of the object
- [ ] at the start: GUI → *Import points (JSON)…* with your file, then go to each point slowly
- [ ] points you teach: `<team>_<what>`
- [ ] at the end: GUI → *Save points (JSON)* → `data/` → commit (the points are cleared after the slot)
- [ ] record frames: GUI → *Save frame* (they come back in the handout zip)
- [ ] swap the pendant person about every 30 minutes
- [ ] last 20 min: last full run, push fixes to `slot/<date>`, robot to `home` (GUI header: **→ home**)
- [ ] after: unzip the handout into `data/`, merge the slot branch at your desk

## When something goes wrong

| | |
|---|---|
| `not_started` | pendant in Remote Control? pop-up on the pendant? |
| `409 … not RUNNING` | GUI: *Power on*, *Release brakes* |
| `503 the 2FG7 does not answer` | GUI → gripper row → **Switch on** (needed after every power-on of the robot) |
| `protective_stop` | what did it hit? GUI: *Unlock protective stop* |
| `422 trajectory starts … away` | `hw.move_joints(positions[0])` first |
| `422 joint speed …` | stretch the times |
| `422 … singularity` | `linear=False`, or approach from another direction |
| `rgbd` depth all 0 near the object | too close (< 0.4 m) or shiny surface |
