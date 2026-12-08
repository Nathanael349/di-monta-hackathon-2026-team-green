# ROS 2 and MoveIt (desk only)

A Docker image with ROS 2 Jazzy, MoveIt 2 and the UR20 model, plus this repo.

```bash
make docker-build     # once, and after pyproject.toml changes (a few GB)
make docker-moveit    # MoveIt + RViz with a pretend UR20; Ctrl-C ends it
make docker-shell     # a shell with ROS sourced; the repo is /ws
```

Inside the shell, `make check` and `make sim` work as usual.

## MuJoCo

The image has MuJoCo. `make mujoco-model` writes the UR20 arm to `data/ur20_mujoco/ur20.xml`
(not committed). It has no gripper, camera, motors, door or screws yet.

`python -m team_solution.cell_model` (no Docker needed once the arm model exists, but needs
data/docs/model.stl) opens a 3D view of our cell with sliders for the door and the joints;
`--check` tries to reach the nut and the handle. Every size in it says whether it was
measured, taken from a photo or a datasheet, or guessed.

## The rule: MoveIt plans, our client moves

**Never use this container on the hardware PC or point `ur_robot_driver` at the robot.**
That would go around the hardware server's checks ([guidelines.md §5](guidelines.md)).
MoveIt's own *Execute* only moves the pretend robot. A plan reaches the real one like any
other trajectory:

```python
hw.run_trajectory(times, positions)  # times: time_from_start in s, positions: rad
```

There is no code for this step yet. Whoever writes it has to get these right, or the server
refuses the plan or the arm goes somewhere else:

| | |
|---|---|
| joint order | sort by `joint_names` into: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 |
| start | plan from `hw.joints()`: the server allows 0.02 rad difference |
| speed | set velocity **and** acceleration scaling to **0.25 or less**. At 1.0, MoveIt plans up to 3.7 rad/s and 5 rad/s². The server refuses more than 1.0 rad/s, but does **not** check acceleration (keep ≤ 1.4 rad/s²) |
| length | ≤ 60 s |
| base frame | the controller's *Base* is the URDF frame `base`, not `base_link` (turned 180° about z) |
| TCP | MoveIt plans to `tool0` (the flange); add `hw.info()["tcp_offset"]` |
| collisions | the model has no gripper, camera, cable, table or object: add what you need to the planning scene |

## If RViz does not open

Run `make docker-shell`, then `LIBGL_ALWAYS_SOFTWARE=1 bash docker/moveit_sim.sh`.
The image uses no NVIDIA driver.
