# Moving the robot

Everything your code can ask of the robot, in joint space and in end-effector (TCP) space,
with examples. The same calls work at your desk (`SimHardware`) and in your slot
(`HardwareClient`).

```python
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.sim_hw import SimHardware

hw = SimHardware()  # own PC: no server, no robot   (make sim)
hw = HardwareClient("http://localhost:8080")  # hardware PC, in your slot   (make run)
```

## Conventions

| | |
|---|---|
| joints `q` | 6 values in **rad**: base, shoulder, elbow, wrist 1, wrist 2, wrist 3 |
| posture `p` | `[x, y, z, rx, ry, rz]`: **m** and a **rotation vector** (axis × angle, rad), of the **TCP** in the robot **base** frame, the same as the teach pendant shows |
| base frame | the controller's *Base* frame. Not ROS `base_link`, which is rotated 180° about z |
| speed, acc | joint moves: rad/s, rad/s² · straight-line moves: m/s, m/s² · omitted → cell defaults |
| time | s |

```python
hw.joints()  # current q
hw.tcp_posture()  # current p
hw.info()  # tcp_offset, limits, camera mount, slot times of the cell
```

## Joint space

```python
# to joint angles
hw.move_joints([0.0, -1.57, 1.57, -1.57, -1.57, 0.0], speed=0.3, acc=0.5)

# relative: wrist 3 by +10°
q = hw.joints()
q[5] += math.radians(10)
hw.move_joints(q)

# several waypoints in one motion, blended (no stop in between); blend radius in m at the TCP
hw.move_path([q1, q2, q3], speed=0.5, blend=0.02)

# a timed trajectory: your timing, exactly (resampled to 50 Hz, servoj)
hw.run_trajectory(times, positions)  # positions[i] = q at times[i]
```

## End-effector (TCP) space

```python
from team_solution import geometry as g

# to a posture, joint-space motion (fast, predictable; the TCP path is a curve).
# The controller solves IK and picks the solution nearest to the current joints.
hw.move_posture(p, speed=0.3)

# to a posture on a straight line (approach, insert, retract); speed in m/s
hw.move_posture(p, linear=True, speed=0.05)

# relative, in the BASE frame: 5 cm up
hw.move_posture(g.relative_posture(hw.tcp_posture(), [0, 0, 0.05], "base"), linear=True)

# relative, in the TOOL frame: 2 cm along the tool's own z axis (towards the part)
hw.move_posture(g.relative_posture(hw.tcp_posture(), [0, 0, 0.02], "tool"), linear=True)

# relative rotation about the tool's z axis by 30°; linear=True keeps the TCP in place on the way
p = g.relative_posture(hw.tcp_posture(), [0, 0, 0, 0, 0, math.radians(30)], "tool")
hw.move_posture(p, linear=True, speed=0.05)
```

With `linear=True`, the server also limits how fast the tool turns: 0.5 rad/s at the maximum
linear speed, and slower in proportion to `speed`. A move with a large rotation takes longer.
`SimHardware` leaves this out of its durations.

**A Cartesian path or trajectory** (straight segments, a spline, a Cartesian DMP rollout ...):
convert the postures to joints, then send them as a joint trajectory.

```python
from team_solution import planning

times, postures = my_planner(start=hw.tcp_posture())  # p(t)
t, q = planning.postures_to_joint_trajectory(
    times, postures, seed=hw.joints(), tcp_offset=hw.info()["tcp_offset"]
)
hw.run_trajectory(t, q)
```

It raises `ValueError` where IK fails or jumps (a singularity). It uses the UR20's nominal
kinematics, so on the real arm a few mm of error is normal. For a precise final posture, end
with `move_posture(p_final, linear=True)`, which uses the controller's calibrated IK.

**A few straight segments, stopping at the corners**: one `move_posture(p, linear=True)` per
corner.

## Tool: the gripper (OnRobot 2FG7)

An electric parallel gripper: you choose a width and a force. Its fingers are mounted outwards,
so the width between them goes from **33 to 71 mm** (`hw.gripper_state()["external_range_mm"]`).

```python
hw.gripper("open")  # widest: 71 mm
r = hw.gripper("close", force_n=40)  # narrowest: 33 mm, or it stops on a part and holds it
assert r["status"] == "done", r
r["grip_detected"], r["width_mm"]  # True and the part's width if it holds one
hw.gripper("move", width_mm=50)  # to a width, e.g. pre-open just wider than the part
hw.gripper_state()  # width_mm, grip_detected, force_n, busy, error, ranges
```

| argument | default | range |
|---|---|---|
| `force_n` | 40 N | 20–80 N on this cell (the organisers can raise it; the gripper can do 140) |
| `speed_pct` | 50 % | 10–100 % |
| `internal` | `False` | `True`: the fingers open *into* a part, e.g. a ring (47–85 mm) |

Each call returns when the fingers have stopped. Values outside the ranges are refused (422)
before anything moves. **`grip_detected`** is the gripper's own report that it holds something
with the force: check it after `close`. A part narrower than 33 mm, or a missed part, gives
`width_mm` 33.0 and `grip_detected: False`.

The gripper does not need a robot program, so it also works **during a motion** (e.g. open it
on the way down) and with the robot stopped. **STOP** stops it too.

**After every power-on of the robot** the gripper is silent and calls fail with `HardwareError
503: the 2FG7 does not answer`. Press **Switch on** in the GUI's gripper row (it moves nothing;
the robot must be on, in Remote, and not moving). Then the gripper answers again.

`SimHardware` has the same gripper. Set `hw.part_width_mm = 45.0` to simulate a part between
the fingers: `close` then stops at 45 mm with `grip_detected: True`.

A typical pick:

```python
hw.move_posture(above, speed=0.3)  # 10 cm above the part
hw.gripper("move", width_mm=part_mm + 10)  # part_mm: e.g. measured with the camera
down = g.relative_posture(hw.tcp_posture(), [0, 0, 0.10], "tool")  # tool z points at the part
hw.move_posture(down, linear=True, speed=0.03)
r = hw.gripper("close", force_n=40)
if not r["grip_detected"]:
    ...  # missed it: open, look again
hw.move_posture(above, linear=True, speed=0.03)  # lift straight up
```

## Taught points

Points taught in the GUI on the hardware PC (`home`, `view_1`, yours as `<team>_<what>`):

```python
hw.points()  # [{"name", "joints", "tcp_posture"}, ...]
hw.go_to_point("home", speed=0.3)
```

All teams share this list, and **your points are cleared after your slot** (`home` and `view_1`
stay). Before that, press **Save points (JSON)** in the GUI, move the file to `data/` and commit
it. In your next slot, press **Import points (JSON)…** in the GUI and choose the file: then
`go_to_point` knows your points again. `home` and `view_1` are never imported. Go to each point
slowly first, because the cell may have changed. Or use the saved joints, without importing:

```python
import json

saved = json.load(open("data/points_2026-12-08_111500.json"))["points"]
points = {p["name"]: p for p in saved}
hw.move_joints(points["red_grasp"]["joints"], speed=0.3)
```

At your desk, `SimHardware(points="data/points_2026-12-08_111500.json")` loads the file. It also
takes the `points.yaml` from your slot handout.

## Results — always check them

Every motion call **blocks until the robot has arrived** (or failed) and returns:

```text
{"status": "arrived" | "failed" | "stopped",
 "reason": null | "not_started" | "stalled" | "protective_stop" | "timeout" | "connection_lost" | "stop",
 "message": "...", "duration_s": 1.58, "final_joints": [...], "final_tcp_posture": [...]}
```

```python
r = hw.move_posture(p, linear=True)
if r["status"] != "arrived":
    raise RuntimeError(f"approach failed: {r['reason']} {r['message']}")
```

A **refused** request raises `HardwareError`, and **nothing moved**:

| `err.status` | why |
|---|---|
| 422 | joint limit · TCP outside the workspace box · speed above the cap · trajectory too fast or not starting at the robot · no IK solution / singularity |
| 404 | unknown point |
| 409 | another motion is running, or the robot is not ready (hardware PC) |
| 503 | the robot controller cannot be reached (hardware PC) |

`hw.stop()` stops a running motion (the GUI's STOP does the same). Stopping is a controlled
deceleration. **The emergency stop is on the pendant.**

## Limits — what is checked for you, and what is not

| checked before anything moves | value |
|---|---|
| joint speed / acceleration caps | ≤ 1.0 rad/s, ≤ 1.4 rad/s² |
| straight-line speed / acceleration caps | ≤ 0.25 m/s, ≤ 1.2 m/s² |
| TCP inside the workspace box, along the whole motion | `hw.info()["limits"]["workspace"]` |
| joint limits at every point | `hw.info()["limits"]` |
| trajectory: starts within 0.02 rad of the robot; no joint faster than the cap; ≤ 60 s | on the robot also: speed slider at 100 % (409 if not; to go slower, use longer times) |

**Not checked: your responsibility.**
- Accelerations inside a trajectory: plan smooth, start and end at rest.
- Collisions of the arm, tool and cable with the object, the table, the robot itself.
- Blend radius vs segment length (the controller rejects a radius larger than half a segment).

## Your own motion planner

Whatever the method, it ends in one of the calls above:

| method | output | send with |
|---|---|---|
| DMP / ProMP in joint space | q(t) | `run_trajectory(times, q)` |
| DMP in Cartesian space | p(t) | `planning.postures_to_joint_trajectory` → `run_trajectory` |
| sampling planner (RRT, PRM, ...) | waypoints q | `move_path(waypoints, blend=…)`, or time-parameterise → `run_trajectory` |
| optimisation (CHOMP, TrajOpt), splines | q(t) | `run_trajectory` |
| MoveIt / ROS | `JointTrajectory` | `time_from_start` → `times`, `positions` → `run_trajectory` |
| example in this repo | — | `planning.joint_line_trajectory(q0, q1, v_max, a_max)` |

Kinematics for your planner: `geometry.fk(q, tcp_offset)` and `geometry.ik(p, seed, tcp_offset)`.
Both use the UR20's nominal DH parameters (standard DH, flange; add the TCP offset):

```text
joint   a [m]     alpha     d [m]
1       0         +pi/2     0.2363
2      -0.8620     0        0
3      -0.7287     0        0
4       0         +pi/2     0.2010
5       0         -pi/2     0.1593
6       0          0        0.1543
```

URDF for ROS-based tools: package `ur_description`, model `ur20`.

## Not available — and how to get it

- velocity commands (`speedj` / `speedl`), force or impedance control, freedrive
- streaming / closed-loop control *during* a motion. Each call is planned, checked, then run.
  Feedback happens between calls, e.g. look → move → look again.
- other tools, digital or analog I/O

**The preferred way to get a new hardware capability:** implement your side in your repo against
a stand-in, then ask the organisers to add a generic, checked call to the hardware server. You
get it with `make update-hw`. Never work around the server. Details:
[guidelines.md, section 5](guidelines.md#5-need-something-the-cell-does-not-offer-the-preferred-way).

## At your desk vs in the slot

`SimHardware` accepts and refuses exactly what the server does, with the same messages. It does
**not** show you:

| at your desk | in the slot |
|---|---|
| no collisions | the arm, tool and cable can hit the object, the table, the robot |
| blends always accepted | the controller rejects a blend radius larger than half a segment |
| accelerations unchecked | a velocity jump becomes a jolt or a protective stop |
| exact nominal kinematics | the real arm is a few mm off the nominal model |
| frames from `--replay` | the camera sees what is there now |

So in the slot: new motions at 10 % → 50 % → 100 % (`speed=`; trajectories: longer times),
someone at the pendant.
