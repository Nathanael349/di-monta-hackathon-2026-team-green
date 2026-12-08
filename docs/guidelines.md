# Team guideline

How the hackathon works for your team: what is yours, how you work between your desk and the robot,
and what to do when you need something the cell does not offer yet.

<!-- ORGANISERS: fill in the task and the evaluation below before forking. -->

## 1. What you get

| | |
|---|---|
| **the cell** | a UR20 robot, a RealSense D455 camera (colour + depth), the object, an OnRobot 2FG7 gripper (width and force) |
| **the hardware PC** | runs the *hardware server*, the only program that talks to the robot and the camera. You use it in your slot |
| **this repository** | your solution. It already runs end to end: look → perceive → plan → act |
| **`SimHardware`** | the robot and camera interface on your own PC, without a robot: develop and test at your desk |

The task and how it is evaluated: *(organisers)*

## 2. What is yours, and what is not

**Yours: everything in this repo,** except the two files below. Perception, planning, task logic,
tests, dependencies, docs: change them as you like. You can also replace the example code
completely.

**Not yours. Don't edit:**

| | why | how it changes |
|---|---|---|
| `team_solution/hw_client.py` | it must match the server on the hardware PC | `make update-hw` gets the organisers' newest version |
| `team_solution/sim_hw.py` | it must refuse what the server refuses | `make update-hw` as well |
| the hardware PC's server, its `config/` (limits, workspace, points file) | shared by all teams | ask the organisers |

`make slot-start` warns the organisers when your `hw_client.py` is older than the server's.

## 3. Working rhythm: desk, slot, desk

The hackathon is mainly **on site**. You develop at your desk, on your own PC, and test at the
robot in your slot.

```text
desk:  develop · make check · make sim (with the cell's recordings) · push to main
slot:  on the robot · make dry-run · make run · Save frame · small fixes → slot/<date> branch
desk:  unzip the handout into data/ · replay it · merge the slot branch · improve
```

**The plan,** for teams red, green and blue:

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

From 8.12. to 14.12., **09:00–09:15** is set-up and **15:45–16:00** is wrap-up. Slots end on time, and the 15-minute breaks are for the changeover.

**Before your slot:**
- On the up-to-date `main`: `make check` passes, and `make sim` runs the whole task.
- A plan: what to try, in which order, which frames to record.
- New dependencies tested on Linux x86_64, Python 3.10+.

**In your slot:** see the README (*In your slot*) and the cheatsheet's slot checklist.

**At the end of your slot:** press **Save points (JSON)** in the GUI, move the file to `data/`
and commit it. The points are then cleared for the next team. In your next slot, load
the file with **Import points (JSON)…** ([motion.md](motion.md#taught-points)).

**After your slot:** the handout zip (frames + `points.yaml`) into `data/`, then
`make sim SIM_ARGS="--points data/points.yaml --replay data/recordings"`.

## 4. Safety at the robot: non-negotiable

- **One of you at the teach pendant, hand near the emergency stop, during every motion.** Swap
  about every 30 minutes.
- Nobody inside the robot's reach while it can move.
- New code runs **slowly first: 10 % → 50 % → 100 %**, the next step only when it ran as
  expected: a tenth, then half of your planned `speed=`; trajectories need the slider at 100 %, so
  stretch their times instead (×10, ×2, ×1). With the robot clear of the object.
- The GUI's STOP and `hw.stop()` stop a motion. **The emergency stop is the red button on the
  pendant.**
- The server's checks (limits, workspace, speed) catch mistakes. They do **not** know about
  collisions, the cable or people.

An organiser may stop your run at any time. Their call is final.

## 5. Need something the cell does not offer? The preferred way

The interface covers motions in joint and TCP space, paths, timed trajectories, the camera,
taught points and the gripper (an OnRobot 2FG7). See
[motion.md](motion.md). Most needs are **your code**:

| you need | do it in your repo |
|---|---|
| a planner, IK, DMPs, splines, relative or tool-frame moves | your code → `move_*` / `run_trajectory` ([motion.md](motion.md)) |
| perception, 3D positions, recordings | your code → `hw.rgbd()` ([camera.md](camera.md)) |
| feedback between motions (look → move → look) | a loop in your code |

If you need a **new hardware capability** (another output, an input, a different tool, force
mode, a velocity command, ...), **do not work around the server**, e.g. by connecting to the
robot directly. Instead:

1. **Implement your side first** in your repo, against a stand-in: a small function in your
   code that will call the new capability. At your desk it does nothing or logs.
2. **Ask the organisers** (issue in the template project, or in person) with:
   - *what*: the capability, e.g. "set standard digital output 3 for 1 s"
   - *why*: what your task needs it for
   - *the call you would like*: e.g. `hw.set_output(3, True)`, its arguments and what it returns
   - *its safety*: what can go wrong on the robot
3. **The organisers add it to the hardware server** as a generic, checked call, so every team
   can use it. They raise `CLIENT_VERSION` and hand it out in the template.
4. **You run `make update-hw`**: the new call is in `hw_client.py` and `SimHardware`. Replace your
   stand-in, test at your desk, use it in your next slot.

The gripper on this cell went exactly this way. It is the worked example (`hw.gripper(...)`,
`motion.md`). Ask early: a new capability needs testing on the robot before teams get it, so plan
a day.

**Also hardware, like a 3D printer:** ask the organisers, and say what you need and what for. Show
them any part before it goes on the robot, because it can change the TCP and the payload.

## 6. Code and git

See [CONTRIBUTING.md](../CONTRIBUTING.md):
- Short branches and merge requests into `main`.
- `make check` before every push, and on `main` after merging. Nothing runs it for you.
- One reviewer per merge request.
- Fixes made in a slot go to a `slot/<date>` branch, pushed before the slot ends.

## 7. Data

- Recordings, model weights and datasets stay out of git, in `data/` (ignored).
- Recordings come from the cell (*Save frame*). Use them for your team; share them only as the
  organisers allow.
- No passwords or tokens in the repo. On the hardware PC, don't store credentials.

## 8. Fair play

- One team at a time on the hardware PC. Your slot ends on time.
- Name the points you teach `<team>_<what>`. Never change or delete another team's points, or
  `home` / `view_1`.
- Don't change the hardware PC's configuration or the server. Ask instead.
- Leave the robot at `home` and the cell as you found it.

## 9. Help

| | |
|---|---|
| organisers on duty | Markus, Daniel, Carlo, Neil. At least one of us is always around :) |
| a question about the interface | [cheatsheet.md](cheatsheet.md), [motion.md](motion.md), [camera.md](camera.md), then the organisers |
| something broke on the robot | stop (pendant), tell the organiser on duty. Don't try to fix the cell yourself |
