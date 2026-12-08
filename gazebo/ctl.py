#!/usr/bin/env python3
# ruff: noqa: E501
"""
Work the Gazebo cell while it runs. Run inside the container (gazebo/run.sh shell).

    gazebo/ctl.py status                 door angle, module lean, catch
    gazebo/ctl.py nut off | on           release / refasten the nut
    gazebo/ctl.py door 8                 push the door open with 8 Nm (negative closes, 0 lets go)
    gazebo/ctl.py gripper 40             stock fingers to 40 mm (33 to 71)
    gazebo/ctl.py arm 0 -90 90 -90 -90 0 [seconds]     joints in degrees
    gazebo/ctl.py home
    gazebo/ctl.py replay door|nut|swing|jaws|remove     play that part of data/cell_sim_log.json
    gazebo/ctl.py remove                 the whole removal, with a verdict (run.sh --jaws first)

Everything here talks to the simulator only (ROS_DOMAIN_ID 42, this PC). Never the real robot.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
HOME = [0, -90, 90, -90, -90, 0]


def sh(*cmd: str, timeout: float = 20) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout


def publish(topic: str, kind: str, data: str = "") -> None:
    sh("gz", "topic", "-t", topic, "-m", f"gz.msgs.{kind}", "-p", data)


def link_poses() -> dict:
    """name -> (position, quaternion xyzw) of everything that moves."""
    text = sh("gz", "topic", "-e", "-t", "/world/cell/dynamic_pose/info", "-n", "1")
    out = {}
    for block in re.split(r"\npose \{|^pose \{", text):
        name = re.search(r'name: "([^"]+)"', block)
        if not name:
            continue

        def vec(tag, keys, block=block):
            found = re.search(tag + r" \{([^}]*)\}", block)
            body = found.group(1) if found else ""
            got = dict(re.findall(r"(\w): ([-\d.e+]+)", body))
            return [float(got.get(k, 1.0 if k == "w" and not body else 0.0)) for k in keys]

        out[name.group(1)] = (vec("position", "xyz"), vec("orientation", "xyzw"))
    return out


def rotate(q, v):
    x, y, z, w = q
    r = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    return [sum(r[i][k] * v[k] for k in range(3)) for i in range(3)]


def lean_deg(model_q, link_q) -> float:
    up = rotate(model_q, rotate(link_q, (0.0, 0.0, 1.0)))
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def world(poses: dict, model: str, link: str, point=(0.0, 0.0, 0.0)) -> list[float]:
    """A point of a link in the world: Gazebo gives the link inside its model, and the model."""
    (mp, mq), (lp, lq) = poses[model], poses[link]
    inside = [a + b for a, b in zip(lp, rotate(lq, point), strict=True)]
    return [a + b for a, b in zip(mp, rotate(mq, inside), strict=True)]


def door_deg() -> float | None:
    text = sh("gz", "topic", "-e", "-t", "/door/state", "-n", "1")
    found = re.search(r"axis1 \{.*?\n\s*position: ([-\d.e+]+)", text, re.S)
    start = float((HERE / "out/start_door_deg.txt").read_text())
    return start + (math.degrees(float(found.group(1))) if found else 0.0)


def status() -> dict:
    poses = link_poses()
    out = {"door_deg": round(door_deg(), 2)}
    if "module_link" in poses and "module" in poses:
        out["module_off_vertical_deg"] = round(
            lean_deg(poses["module"][1], poses["module_link"][1]), 2
        )
        # bottom middle of the module, in the robot's base frame
        out["module_bottom"] = [
            round(v, 3) for v in world(poses, "module", "module_link", (0.045, -0.25, 0.235 + 1.03))
        ]
    if "wedge" in poses and "catch" in poses:
        out["catch_wedge_z"] = round(world(poses, "catch", "wedge")[2], 4)
    return out


def arm(waypoints_deg_or_rad: list, times: list[float], radians: bool = False) -> str:
    points = []
    for q, t in zip(waypoints_deg_or_rad, times, strict=True):
        rad = [float(v) if radians else math.radians(float(v)) for v in q]
        points.append(
            f"{{positions: {rad}, time_from_start: {{sec: {int(t)}, nanosec: {int((t % 1) * 1e9)}}}}}"
        )
    goal = f"{{trajectory: {{joint_names: {JOINTS}, points: [{', '.join(points)}]}}}}"
    controllers = sh("ros2", "control", "list_controllers", timeout=30)
    name = "scaled_joint_trajectory_controller"
    if not re.search(rf"^{name}\s.*\sactive", re.sub(r"\x1b\[[0-9;]*m", "", controllers), re.M):
        name = "joint_trajectory_controller"
    result = sh(
        "ros2",
        "action",
        "send_goal",
        f"/{name}/follow_joint_trajectory",
        "control_msgs/action/FollowJointTrajectory",
        goal,
        timeout=times[-1] * 3 + 60,
    )
    last = result.strip().splitlines()[-1] if result.strip() else f"no answer from {name}"
    print(last)
    if "SUCCEEDED" not in last:
        why = re.findall(r"error_string: (.*)", result)
        print("   controller says:", why[-1] if why else "nothing")
    return last


def replay(part: str) -> str:
    log = json.loads((HERE.parent / "data/cell_sim_log.json").read_text())["log"]
    rows = [
        r for r in log if r["state"].split(":")[0].startswith(part) or r["state"].startswith(part)
    ]
    if not rows:
        sys.exit(
            f"nothing for '{part}' in data/cell_sim_log.json; states: {sorted({r['state'] for r in log})}"
        )
    t0 = rows[0]["t"]
    chosen = rows[::3] + [rows[-1]]
    times, waypoints, last = [], [], -1.0
    for r in chosen:
        t = 4.0 + (r["t"] - t0)  # 4 s to get to the start
        if t > last + 0.05:
            times.append(round(t, 2))
            waypoints.append(r["joints"])
            last = t
    print(f"{part}: {len(times)} waypoints, {times[-1]:.0f} s")
    return arm(waypoints, times, radians=True)


def say(step: str) -> dict:
    now = status()
    x, y, z = now["module_bottom"]
    print(
        f"{step:34s} module {now['module_off_vertical_deg']:5.1f} deg off vertical, bottom x {x:+.3f} y {y:+.3f} z {z:+.3f}",
        flush=True,
    )
    return now


def swing_mm(messages: int = 240) -> float:
    """How far the module moves over a few seconds of consecutive pose messages (every one, so a
    swing cannot hide between samples)."""
    text = sh(
        "gz", "topic", "-e", "-t", "/world/cell/dynamic_pose/info", "-n", str(messages), timeout=60
    )
    spread = []
    for axis in ("x", "y"):
        values = [
            float(v)
            for v in re.findall(
                r'name: "module"\s+id: \d+\s+position \{[^}]*?\b' + axis + r": ([-\d.e+]+)", text
            )
        ]
        spread.append(max(values) - min(values) if values else float("nan"))
    return max(spread) * 1000


def settle(limit: float = 150.0) -> bool:
    """Wait until the swinging module is still. The model's origin is about 1.8 m below the hooks,
    so 6 mm there is about 2 mm at the module's bottom."""
    start = time.time()
    while time.time() - start < limit:
        if swing_mm() < 6:
            return True
    return False


def remove() -> None:
    """The whole removal with the custom fingers (start the simulator with: gazebo/run.sh --jaws)."""
    if status()["module_off_vertical_deg"] > 1.0:  # still bolted at its slant
        say("start (nut on)")
        publish("/nut/detach", "Empty", "unused: true")
        if not settle():
            print("RESULT: not run, the module keeps swinging: use gazebo/run.sh --jaws --nut-off")
            return
    hung = say("hanging, nut off")
    if "SUCCEEDED" not in replay("jaws"):
        say("arm stopped on the way")
        print("RESULT: the arm could not get under the module")
        return
    say("fingers under the module")
    arrived = "SUCCEEDED" in replay("remove")
    time.sleep(5)
    end = say("pulled, lifted, drawn out")
    dropped = end["module_bottom"][2] - hung["module_bottom"][2]
    moved = math.dist(end["module_bottom"][:2], hung["module_bottom"][:2])
    if not arrived:
        print(
            "RESULT: FAILED, the controller gave up on the removal moves (the arm was blocked or fell behind)"
        )
    elif dropped < -0.05:
        print(f"RESULT: FELL, the bottom is {-dropped * 100:.0f} cm lower than where it hung")
    elif moved < 0.08:
        print(f"RESULT: NOT removed, it moved only {moved * 100:.0f} cm and is still on the door")
    elif end["module_off_vertical_deg"] > 12:
        print(
            f"RESULT: off the door but tipping, {end['module_off_vertical_deg']:.0f} deg off vertical"
        )
    else:
        print(
            f"RESULT: on the fingers, {moved * 100:.0f} cm out, {end['module_off_vertical_deg']:.0f} deg off vertical"
        )


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    what, rest = argv[0], argv[1:]
    if what == "status":
        print(status())
    elif what == "nut":
        publish("/nut/detach" if rest[0] == "off" else "/nut/attach", "Empty")
        print("nut", rest[0])
    elif what == "door":
        closing = float((HERE / "out/closing_torque.txt").read_text())
        publish(
            "/model/door/joint/door_open/cmd_force", "Double", f"data: {float(rest[0]) - closing}"
        )
        print(f"door torque {float(rest[0])} Nm (closer {closing} Nm)")
    elif what == "gripper":
        opening = (float(rest[0]) - 33.0) / 2000.0  # each finger's travel from closed, m
        for side in "lr":
            publish(f"/gripper/finger_{side}", "Double", f"data: {opening + 0.0165}")
        print("gripper", rest[0], "mm")
    elif what == "arm":
        arm([rest[:6]], [float(rest[6]) if len(rest) > 6 else 8.0])
    elif what == "home":
        arm([HOME], [8.0])
    elif what == "replay":
        replay(rest[0])
    elif what == "remove":
        remove()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
