# ROS 2 + MoveIt in Docker

Plan motions in RViz with MoveIt, and execute them on `SimHardware` or, in your slot, through
the hardware server. Everything ROS runs in one slim Docker image. On the host you only need
Docker and `make`. Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [guidelines.md](guidelines.md)
first: everything there still applies.

## Quick start

```bash
make ros-sim          # first time: builds the image (~2.5 GB, a few minutes), then RViz opens
```

In RViz (*MotionPlanning* panel, *Planning* tab):

1. Drag the arm's interactive marker (the orange arm is the goal), or pick a *Goal State*: `home`, `view_1`.
2. **Plan**: the path is animated. Check it.
3. **Execute**: the arm moves (here: on `SimHardware`).

*Velocity/Acceleration Scaling* starts at 0.1 (10 %). `Ctrl-C` in the terminal stops everything.

## How it works

```text
            ┌───────────────────── Docker: team-green/ros2:humble ────────────────────┐
  RViz ───► │ move_group (MoveIt) ── FollowJointTrajectory ──► hw_bridge              │
            │        ▲                                          │ SimHardware (sim)   │
            │        └──────────── /joint_states ◄──────────────┤ HardwareClient ─────┼─HTTP─► hardware server ─► UR20
            └─────────────────────────────────────────────────────────────────────────┘
```

- **`hw_bridge`** ([ros2_ws/src/team_green_ros](../ros2_ws/src/team_green_ros)) is the only node
  that reaches the robot, and it does so only through `HardwareClient`, the same as `make run`.
  MoveIt's *Execute* becomes `hw.run_trajectory(times, positions)`. The server (or `SimHardware`)
  checks it and refuses what is unsafe before anything moves. A refusal shows up in RViz as a
  failed execution, with the server's message in the terminal. Cancelling (*Stop* in RViz, or
  `Ctrl-C`) calls `hw.stop()`.
- The conversion itself (joint names → our order, time scaling) is plain Python in
  [team_solution/joint_trajectory.py](../team_solution/joint_trajectory.py), so `make check`
  tests it without Docker.
- The model comes from `ur_description` (`ur_type:=ur20`). The MoveIt config (SRDF, KDL IK, OMPL,
  limits = the server's caps: 1.0 rad/s, 1.4 rad/s²) is in `team_green_ros/config/`.
- Joint angles are the same in ROS and on the controller. Only Cartesian poses differ: ROS
  `base_link` is the controller's *Base* rotated 180° about z (the URDF's `base` frame is the
  controller's *Base*).

## Commands

| | |
|---|---|
| `make ros-sim` | MoveIt + RViz + bridge on `SimHardware` |
| `make ros-mujoco` | the same against the MuJoCo cell (`make mujoco` first, [mujoco.md](mujoco.md)) |
| `make ros-run` | the same against the hardware server `URL=` (default `http://localhost:8080`). **Your slot only** |
| `make door-moveit URL=...` | the door task with its free moves planned by MoveIt (needs `ros-mujoco` or `ros-run` running) |
| `TIME_SCALE=10 make ros-run` | stretch every trajectory ×10 (also works with `ros-sim`) |
| `make ros-shell` | shell in the container (ROS sourced; `ros2 topic list`, ...) |
| `make ros-up` / `ros-down` | long-lived container, then `docker compose -f docker/docker-compose.yml exec ros2 bash` |
| `make ros-build` | `colcon build` of `ros2_ws` (the run targets do it for you) |
| `make ros-test` | `colcon test` |
| `make ros-setup` | rebuild the image, after a change in `docker/` |
| `make ros-clean` | remove `ros2_ws/{build,install,log}` |

The `ros-*` targets need nothing but Docker. The old targets (`install`, `check`, `sim`, `run`)
don't need Docker and are unchanged.

## Why it runs on any PC

The same pattern as `ctrl_weld`, kept slim:

- **The image holds dependencies only** ([docker/ros2.Dockerfile](../docker/ros2.Dockerfile)):
  `ros:humble-ros-base` (ROS 2 Humble, Ubuntu 22.04, Python 3.10) + MoveIt (move_group, OMPL,
  KDL, RViz plugin) + `ur_description` + RViz, and `team_solution`'s Python dependencies from apt
  (numpy 1.21, scipy 1.8, OpenCV 4.5). `make ros-setup ROS_BASE=osrf/ros:humble-desktop` builds
  on that image instead, if it's already on the PC (less to download and store). No Gazebo, no desktop image, no source builds.
  The cell is simulated in MuJoCo in the venv instead ([mujoco.md](mujoco.md)): `make ros-mujoco`
  drives it from RViz. The image only writes the UR20 model for it (`make mujoco-model`).
- **Your checkout is bind-mounted** at `/ws`. colcon builds into `ros2_ws/` of this checkout
  (`--symlink-install`), so a code change needs no image rebuild, and each clone or worktree has
  its own build.
- **It runs as your UID,** so files created in the repo are not root-owned.
- **No GPU, no devices, no `--privileged`.** RViz renders with Mesa in software. The make
  targets run `xhost +SI:localuser:$USER`, so the container's window opens on your desktop (X11
  or XWayland).
- **Host networking,** so the bridge reaches the server on `localhost:8080`. Nodes only discover
  nodes on this PC (`ROS_LOCALHOST_ONLY=1`, `ROS_DOMAIN_ID=42`), never another
  team's. Two stacks on the same PC (two clones, or `ros-sim` while testing) need different
  domains, or their MoveIt and bridges answer each other: `ROS_DOMAIN_ID=43 make ros-sim`.

## Rules

1. **ROS never talks to the robot directly.** No `ur_robot_driver`, RTDE, URScript sockets or
   robot IP, in or out of Docker. Everything goes through `hw_bridge` → hardware server. Need
   something the server can't do? Use
   [the preferred way](guidelines.md#5-need-something-the-cell-does-not-offer-the-preferred-way).
2. **10 % → 50 % → 100 %** ([guidelines.md §4](guidelines.md#4-safety-at-the-robot-non-negotiable)).
   On the robot, start with RViz's *Velocity Scaling* at 0.1 (the default), or with `TIME_SCALE=10`.
   Go faster only after the motion ran as expected. Never raise limits in `joint_limits.yaml`
   above the server's caps.
3. **Plan, look, then execute.** RViz shows the path. The server does **not** check collisions
   with the table, object or cable. Until we add them to the planning scene, MoveIt doesn't know
   about them either.
4. **Pure core, thin nodes.** Logic goes in `team_solution/` with tests. ROS nodes only convert
   messages. `team_solution` never imports `rclpy`: `make run` must work without ROS.
5. **Dependencies:** apt packages go in `docker/ros2.Dockerfile` (then `make ros-setup`). Keep the
   image slim: add a package only when a node needs it, and say why in the merge request.
6. **Don't edit** `hw_client.py` / `sim_hw.py`. Use `make update-hw`.
7. **Never commit** `ros2_ws/{build,install,log}`, bags or recordings.

## Before every push

```bash
make check                  # host: ruff + pytest (includes the trajectory conversion)
make ros-build ros-test     # if you touched docker/ or ros2_ws/
make ros-sim                # if you touched the bridge or MoveIt config: Plan + Execute once
```

In the merge request, say which of these you ran.

## The door task with MoveIt

`make door-moveit` runs the door task ([mujoco.md](mujoco.md#the-door)) as the ROS node
`door_task`, with `MoveItPlanner` planning its free moves: home, to the knob, to the door's
edge, and home after letting go. The contact moves (pushing the knob, onto the edge, the swing,
off the edge) stay the task's own checked waypoints: they follow the door and the arc about its
hinge, which a planner doesn't know. Every motion goes to the hardware server as
`hw.run_trajectory` or `move_path`, which checks it before anything moves.

```bash
make mujoco                                       # 1: the cell
make ros-mujoco                                   # 2: MoveIt + RViz (you see the scene)
make door-moveit URL=http://localhost:8081        # 3: the task
make door-moveit URL=http://localhost:8081 DOOR_ARGS="--cabinet 0.05 -0.05 -3 2 -4"  # moved
```

(`--cabinet` tells the task where the cell's cabinet is when `make mujoco` was started with the
same `--cabinet`; on the robot `--perceive` finds it.)

MoveIt's collision scene is built from `team_solution/door_cell.json` (`team_solution/scene.py`):
the cabinet's and door's CAD at the found pose and the door's current angle, the table, the
floor, and the tool (ECBPi, cup, D455) attached to `tool0`. Two settings keep its paths clear,
both found by measuring MoveIt's paths with `mujoco_cell.door_plan`'s checker:

- **Padding 2.5 cm** on the arm (`joint_limits.yaml`) and on the tool. MoveIt doesn't pad objects
  attached to the arm (with the cup 1 cm off the door it called the state valid), so
  `MoveItPlanner` grows the tool's shapes itself (`TOOL_PAD`).
- **A finer collision check along each path** (`ompl_planning.yaml`,
  `longest_valid_segment_fraction`): with the default, paths passed 0.5 cm closer between their
  checked states.

With both, 11 runs over 5 cabinet poses kept at least 3.6 cm from the cell and 4.1 cm from the
arm itself. Without them, paths came within 0.1 cm of the door. OMPL is random: a path that
fails MoveIt's final check is planned again (3 tries), then the task stops before moving.

`--perceive` needs scipy in the image (`make ros-setup` after this change; it needs about
2 GB of free disk).

## On the hardware PC

- **Ask the organisers first** whether Docker may run there. Until then, `make run` (plain venv)
  is how we run in the slot, and `make ros-sim` is a desk tool.
- Build the image before the slot (it needs internet). If needed, bring it with
  `docker save team-green/ros2:humble | gzip > img.tgz` and `docker load < img.tgz`.
- Leave the PC as you found it: no running containers (`make ros-down`).

## Next steps

- Collision objects in RViz's own planning (the door task adds the cell's; RViz's interactive
  planning only sees them while `door-moveit` has placed them). The workspace box isn't one:
  MoveIt can plan a path that leaves the box (e.g. TCP above z = 1.6 m). The server and
  `SimHardware` then refuse it and nothing moves, but you have to plan again.
- The TCP and gripper in the URDF (from `hw.info()["tcp_offset"]`), so you can drag the TCP
  instead of `tool0`.
- Start the sim from the cell's taught points (`--points`), like `make sim`.
