# The cell in Gazebo

Desk only. It runs in the project's Docker image and cannot reach the real robot.

**Needs, once:** `make docker-build`, then `make mujoco-model` (the UR20 meshes into
`data/ur20_mujoco/`), and the module scan at `data/docs/model.stl` from the team drive. `data/` is
never committed.

```bash
gazebo/run.sh                  # Gazebo window: cell, UR20, gripper, camera. Door open on the catch
gazebo/run.sh shell            # in a second terminal: a shell inside the running simulator
gazebo/run.sh panel            # sliders and buttons: joints, tool jog, gripper, nut, door
```

In that shell:

```bash
gazebo/ctl.py status                       # door angle, module lean
gazebo/ctl.py nut off                      # the module swings from 4 deg towards plumb  (nut on: refasten)
gazebo/ctl.py door -25                     # push the door shut with 25 Nm (the catch holds it); door 0 lets go
gazebo/ctl.py arm 40 -70 90 -110 -90 0     # joints in degrees, the same numbers as on the pendant
gazebo/ctl.py gripper 40                   # mm
gazebo/ctl.py home
gazebo/ctl.py replay nut                   # play the planned moves of that stage (door, nut, jaws, remove)
```

`replay` reads `data/cell_sim_log.json`; make it with `.venv/bin/python scripts/cell_sim.py`.

**Change the machine** (the next `run.sh` rebuilds it):

| option | what it does |
|---|---|
| `--door 0` | start with the door shut |
| `--no-catch` | the door shuts by itself |
| `--dx 0.04 --dy -0.02 --yaw 3` | the machine stands somewhere else (misalignment) |
| `--lean 4 --lean-to side` or `back` | which way the cabinet leans |
| `--mount` | plate plumb, the 4 deg is in the module's mount |
| `--jaws` | the two removal fingers instead of the stock ones |
| `--nut-off` | nut gone, module already hanging plumb (use this for removal) |

To watch the removal: `gazebo/run.sh --jaws --nut-off`, then in `gazebo/run.sh shell` run `gazebo/ctl.py remove`.

**In the window:** the ⋮ menu (top right) has *Apply Force Torque* (push any part), *Image Display*
(topic `/camera/image` or `/camera/depth_image`) and *Transform Control* (move things).
The camera is also on the ROS topics `/camera/image`, `/camera/depth_image`, `/camera/camera_info`.

## What was checked (8 December, headless)

| | result |
|---|---|
| Gazebo's world against the robot's own kinematics | same frame, 0.0 mm |
| door on the sprung catch | rests at 90.1 deg, holds a 25 Nm push |
| no catch | gravity shuts the door |
| nut off | module swings +-3.9 deg about plumb and **never settles** (nothing damps it). An earlier version of this table read that swing as settling, and the notches were then also pushing on the module's body (fixed) |
| `ctl.py remove` (fingers, `--nut-off`) | **fails**: the fingers go under cleanly and the top unhooks, then the module topples off sideways and ends 47 deg over |
| replay of the door moves on a shut door | the fingers drag it by the handle to 90 deg, onto the catch |
| controllers, camera | active; 1280 x 720, focal length 649 px; real-time speed |

## Where it differs from the real cell

- **Real:** UR20 links, joint limits and masses (`ur_description`); sizes that were taped.
- **Guessed** (as in `cell_model`): door mass and closing force, hook shape, tube height, catch
  spring, camera position. See `docs/model.md`.
- **Camera:** D455-like field of view and a little noise. Not the real depth behaviour: black or
  shiny surfaces give perfect depth here and may give none on the cell.
- **Arm control:** ros2_control, not the organisers' HTTP server. Your `team_solution` code does
  not run against this yet, and none of the server's refusals (speed, workspace box) apply.
- **Module:** collision boxes fitted to the scan, within about 1 mm of its clearance to the tube.
- **No screw thread:** the nut is a joint that is switched off. **No latch:** the lock paddle is not
  modelled. **No force sensor.**
- **Removal is not shown to work** in any simulation here; do not read a lucky run as proof.
