# Team <name> — hackathon 2026

<!-- TODO(team): replace <name> above; add your members and one line on your approach. -->

Our solution for the hackathon task on the UR20 + RealSense D455 cell.

**Start with [docs/guidelines.md](docs/guidelines.md)**: what is yours, the rhythm between your
desk and the robot, safety, and how to get new hardware capabilities.
**Everything on one page: [docs/cheatsheet.md](docs/cheatsheet.md).** In detail:
[docs/motion.md](docs/motion.md) (every way to move the robot, joint and TCP space, your own
planner) and [docs/camera.md](docs/camera.md) (frames, pixels to 3D, recordings).

## How it works: develop at your desk, test in your slot

The hackathon is mainly **on site**: you develop at your desk, on your own PC, and test at the
robot in your slot.

```text
own PC        make sim  ──►  SimHardware (in your program: no server, no robot)
              git push
hardware PC   (your slot)  git pull  ──►  make run  ──HTTP──►  hardware server ──►  UR20 + D455
```

**Same code in both places.** Only the `hw` object differs:

```python
hw = SimHardware()  # own PC  (python -m team_solution --sim)
hw = HardwareClient("http://localhost:8080")  # hardware PC (python -m team_solution)
```

`SimHardware` refuses exactly what the hardware server refuses: joint limits, the workspace
box, speed caps, trajectories that are too fast or don't start at the robot. A refusal at
your desk costs you a second; in your slot it costs you minutes. It does **not** simulate physics,
collisions or how the camera really sees the object. That is what the slot is for.

You never connect to the robot directly. On the hardware PC the server checks every motion
and refuses what is unsafe *before* anything moves.

## On your own PC

```bash
git clone <your team repo> && cd <repo>
make install          # .venv + this package + dev tools
make check            # lint + tests — run it before every push
make sim              # the whole task against SimHardware
```

Make the simulation more like the cell with files the organisers hand out after each slot
(put them in `data/`; only `points*.json` there is committed):

```bash
make sim SIM_ARGS="--points data/points.yaml --replay data/recordings"
```

- `points.yaml`: the points taught on the cell (`home`, `view_1`, yours). The GUI's
  **Save points (JSON)** gives you the same points as a `.json` file you can commit in `data/`;
  `--points` takes both
- `recordings/`: frames you saved in your slot (GUI → *Save frame*), with the robot posture
  and camera calibration of each frame. Perception then runs on real images.

## Before your slot

The teams are **red, green and blue**:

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

From 8.12. to 14.12., **09:00–09:15** is set-up and **15:45–16:00** is wrap-up. Slots end on time, and the
15-minute breaks are for the changeover. The GUI header shows the team and the minutes left. Arrive with:

- [ ] on the up-to-date `main`: `make check` passes, and `make sim` runs the whole task
- [ ] a plan: what to try, in which order, what to record (frames for perception!)
- [ ] the points you need, named `<team>_<what>`. Teach the missing ones in the first minutes.
- [ ] new dependencies tested on Linux x86_64, Python 3.10+ (the hardware PC)

## In your slot

The organisers run the slot start in the 15 minutes before your slot: your repo is cloned to
`~/teams/<team>` on the hardware PC and installed. In your first slot (Mon 7.12., 45 minutes),
do the GUI tutorial, then `make dry-run`. From 8.12., a plan for the 2 hours:

| | |
|---|---|
| 0:00 – 0:20 | safety briefing, pendant person; GUI → *Import points (JSON)…* with your file; gripper row → *Switch on* if it says `no answer`; teach missing points; `make dry-run` |
| 0:20 – 1:00 | first runs at low speed; *Save frame* at every view: images for your desk work |
| 1:00 – 1:40 | fixes and more runs; commit and push each fix right away |
| 1:40 – 2:00 | last full run; push everything; robot to `home` (GUI header: **→ home**) |

Swap the pendant person about every 30 minutes. Then:

```bash
make gui              # open the GUI in the browser
make dry-run          # go to the view point, take a frame, detect — no task motion
make run              # the whole task — low speed first, one of you at the pendant
```

The GUI (<http://localhost:8080>, `make gui`) shows the robot, the camera and the Python call behind every
button. Fix code on the hardware PC only for small things; commit and push them to a branch
(`slot/<date>`) so nothing is lost, and merge them at your desk. Before the end, press **Save points
(JSON)** in the GUI and commit the file in `data/`: after your slot, the points are **cleared**
for the next team. The organisers then hand you your recordings and the current `points.yaml`.

This repo's docs cover everything your code can do: [docs/motion.md](docs/motion.md),
[docs/camera.md](docs/camera.md). The GUI on the hardware PC has a step-by-step tutorial for
the first minutes.

## Layout

```text
team_solution/
├── hw_client.py    talks to the hardware server — organisers' file: `make update-hw`, don't edit
├── sim_hw.py       SimHardware: the same interface, no server — organisers' file, don't edit
├── geometry.py     postures, pixel → 3D point, camera → robot base, UR20 FK / IK
├── perception.py   TODO: find what the task needs in a frame      → list[Detection]
├── planning.py     TODO: plan the motion                          → path or (times, positions)
├── task.py         TODO: the task step by step: look → perceive → plan → act
└── __main__.py     `python -m team_solution [--dry-run] [--url ...]`
tests/
├── test_sim_hw.py  the simulator refuses what the server refuses
└── test_solution.py
data/               recordings and weights — not committed (see data/README.md)
docs/guidelines.md  the team guideline: what is yours, rhythm, safety, new capabilities
docs/cheatsheet.md  commands, the hw interface, limits, camera, slot checklist
docs/motion.md      moving the robot: joint and TCP space, relative moves, own planners
docs/camera.md      frames, depth, pixel → robot base, recordings
docs/presentation.ppsx  the day-1 presentation (PowerPoint Show: opens as a slide show)
```

## The interface in a few lines

```python
from team_solution import geometry as g
from team_solution.hw_client import HardwareClient

hw = HardwareClient("http://localhost:8080")  # or SimHardware()
hw.state()  # joints (rad), tcp_posture [x,y,z,rx,ry,rz] (m, rad), modes
hw.go_to_point("home")  # points taught in the GUI
hw.move_joints(q, speed=0.3)  # joint move, rad
hw.move_posture(posture, linear=True, speed=0.05)  # TCP move, base frame
hw.move_posture(g.relative_posture(hw.tcp_posture(), [0, 0, 0.02], "tool"), linear=True)
hw.move_path(waypoints, blend=0.02)  # your planner's waypoints
hw.run_trajectory(times, positions)  # your planner's timed trajectory
frame = hw.rgbd()  # colour, depth (aligned), intrinsics, robot posture
hw.gripper("close", force_n=40)  # OnRobot 2FG7: stops on a part; r["grip_detected"]
hw.stop()
```

Every move blocks until the robot has arrived and returns `{"status": "arrived" | "failed" |
"stopped", ...}`. Check it. A refused move raises `HardwareError`, and then nothing moved.

## Rules at the robot

- One person at the pendant, hand near the emergency stop, during **every** run.
- New code runs at 10 % → 50 % → 100 % speed, the next step only when it ran as expected:
  a tenth, then half of your planned `speed=`; trajectories need the slider at 100 %, so
  stretch their times instead (×10, ×2, ×1). Away from the object.
- Name the points you teach `<team>_<what>`. Leave the robot at `home`.

## Working together

See [CONTRIBUTING.md](CONTRIBUTING.md): short branches, merge requests into `main`,
`make check` before every push.

## This repository is forked from the team template

Every team gets a fork of the same template; only the README title and members differ. The
package is called `team_solution` in every fork, so the commands are the same for every team.
Organisers: after forking, remove the fork relationship (GitLab: *Settings → General →
Advanced → Remove fork relationship*). Otherwise merge requests target the template, and
teams could see each other's merge requests there.

