# Team green: UR20 + D455 + OnRobot 2FG7 cell (hackathon 2026)

Start with `docs/guidelines.md` (rules, slots, what is ours) and `docs/cheatsheet.md`.

## Branch context: read it first

Each long-lived branch has a context file: `docs/branches/<branch, "/" as "-">.md`. For
example, `feat/simulation-mujoco` has `docs/branches/feat-simulation-mujoco.md`. At the start
of a session, run `git branch --show-current` and read that file if it exists. It covers what
the branch is for, what is built, the decisions and why, and what is still open. When you finish
work on a branch, update its file in the same commit: the state, the numbers, the open items.

## Hard rules: the robot

- ROS and our code never talk to the robot directly, only through the hardware server
  (`HardwareClient`, `make run`, `make ros-run`).
- Touch the robot only in our slot, with someone at the e-stop. New motions run at 10 % → 50 %
  → 100 % speed (`--scale 0.1`, then 0.5, then 1).
- `team_solution/hw_client.py` and `team_solution/sim_hw.py` belong to the organisers
  (`make update-hw` overwrites them): don't edit them.
- Don't change the hardware PC's config or server: ask the organisers.
- No credentials on the hardware PC: no tokens in URLs or credential helpers. Never run a CI
  runner on a computer that can reach the robot.

## How we work

- Commits: `feat: ...` / `fix: ...`, imperative, ≤ 72 characters. **No `Co-Authored-By` or
  other Claude/AI attribution lines** in commits or merge requests.
- Push to the feature branch. The user merges through GitLab merge requests
  (git-ce.rwth-aachen.de). Commit or push only when asked.
- Don't commit data archives (`*.zip` in the root: recorded frames).
- Before a commit, run `make check` (ruff + pytest) and check its exit code. ROS package tests
  run in the container:
  `docker compose -f docker/docker-compose.yml run --rm ros2 bash -c 'source /opt/ros/humble/setup.bash && cd ros2_ws/src/team_green_ros && python3 -m pytest -q test'`
  After a change to the ROS package, run `make ros-build`.
- Docs are kept with the code: `docs/mujoco.md`, `docs/ros_docker.md`, `CHANGELOG.md`
  (Unreleased).

## The workstation

- The disk is nearly full (< 1 GB free). Put temporary files in `/dev/shm`. Don't delete Docker
  images, caches or data without asking.
- The user often has `make mujoco-knob` / `make mujoco` running on port 8081 (ROS domain 42).
  For your own test runs, use another port (`--port 8082`, `MUJOCO_PORT=8082`) and
  `ROS_DOMAIN_ID=43`. Never kill processes you didn't start.
- To stop your own processes, find them by port (`ss -ltnp`) or PID. `pkill -f` / `pgrep -f`
  patterns can match the calling shell.
- Headless MuJoCo rendering: `MUJOCO_GL=egl`.
