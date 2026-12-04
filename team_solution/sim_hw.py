"""
A stand-in for the hardware server, for your own PC: same methods as
``HardwareClient``, no server, no robot.

    from team_solution.sim_hw import SimHardware
    hw = SimHardware()                       # or SimHardware(replay="data/cell_recordings")
    hw.move_joints([0.1, -1.57, 1.57, -1.57, -1.57, 0.0])

What it does:

* keeps joint positions and moves them to each target (no physics, no collisions,
  no 3D view; by default instantly, ``realtime=True`` takes the expected time)
* **refuses what the real server refuses**, with the same ``HardwareError`` (HTTP 422 /
  409): joint limits, TCP outside the workspace box, speed caps, trajectories that are too
  fast or do not start at the robot, postures without an IK solution
* camera: replays frames recorded on the real cell (``*_color.png``, ``*_depth.png``,
  ``*_meta.json`` from the GUI's *Save frame*), or a synthetic box on a table

What it does not tell you: whether the robot hits the object, the table or itself,
whether a blended path is accepted by the controller, and how the real camera sees the
object. That is what your slot on the hardware PC is for.

The limits below mirror the hardware PC's ``config/hardware.yaml``. If you have the
hardware repository, pass its file instead: ``SimHardware(config="…/config/hardware.yaml")``.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np

from team_solution.geometry import (
    fk,
    ik,
    matrix_to_posture,
    matrix_to_rotvec,
    posture_to_matrix,
    rotvec_to_matrix,
)
from team_solution.hw_client import HardwareError

HOME = [0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0]

DEFAULT_CONFIG = {
    "robot": {"tcp_offset": [0.0] * 6},
    "limits": {
        "joint_min_deg": [-360] * 6,
        "joint_max_deg": [360] * 6,
        "joint_speed_max": 1.0,
        "joint_acc_max": 1.4,
        "linear_speed_max": 0.25,
        "linear_acc_max": 1.2,
        "joint_speed_default": 0.3,
        "joint_acc_default": 0.5,
        "linear_speed_default": 0.05,
        "linear_acc_default": 0.5,
        "workspace": {"x": [-1.4, 1.4], "y": [-1.4, 1.4], "z": [0.05, 1.6]},
        "trajectory_start_tolerance_rad": 0.02,
        "trajectory_max_duration_s": 60,
    },
    "camera": {"mount": "wrist", "extrinsics": None, "width": 1280, "height": 720},
    # the gripper, as on the cell: an OnRobot 2FG7 (type "digital_output": the one-output example)
    "gripper": {
        "enabled": True,
        "type": "twofg",
        "force_default": 40,
        "force_max": 80,
        "speed_default": 50,
        "output": "tool",
        "pin": 0,
        "close_value": True,
        "settle_s": 0.5,
    },
}

DEFAULT_POINTS = [
    {"name": "home", "joints": HOME},
    {"name": "view_1", "joints": [0.2, -1.4, 1.5, -1.6, -1.57, 0.0]},
]


# The 2FG7 on the cell: fingers mounted outwards. Internal width = external + 14 mm.
TWOFG_RANGE_MM = (33.0, 71.0)
TWOFG_INTERNAL_OFFSET_MM = 14.0
TWOFG_FORCE_MIN_N, TWOFG_FORCE_HW_MAX_N = 20.0, 140.0
TWOFG_MM_PER_S_AT_100 = 175.0  # roughly what the cell showed


def _refuse(message: str, status: int = 422) -> HardwareError:
    return HardwareError(status, message)


class SimHardware:
    def __init__(
        self,
        config: str | Path | dict | None = None,
        points: str | Path | list[dict] | None = None,
        replay: str | Path | None = None,
        realtime: bool = False,
    ) -> None:
        self.cfg = _load_config(config)
        self.lim = self.cfg["limits"]
        self.tcp_offset = self.cfg["robot"].get("tcp_offset")
        self.q_min = [math.radians(v) for v in self.lim["joint_min_deg"]]
        self.q_max = [math.radians(v) for v in self.lim["joint_max_deg"]]
        self._points = _load_points(points)
        self._frames = _load_replay(replay) if replay else []
        self._frame_i = 0
        self.realtime = realtime
        self.q = list(HOME)
        self.digital_outputs = 0  # bit field, as the robot reports it
        self.gripper_width_mm = TWOFG_RANGE_MM[1]  # 2FG7: external width, starts open
        self.gripper_force_n = 0
        self.gripper_holding = False
        # 2FG7: width of a part between the fingers (external grip). Set it in a test to
        # simulate one: "close" then stops at that width with grip_detected = True.
        self.part_width_mm: float | None = None
        self.log: list[tuple[str, object]] = []  # every accepted command, for tests
        self.last_result: dict | None = None

    # ------------------------------------------------------------- state

    def state(self) -> dict:
        return {
            "backend": "team-sim",
            "connected": True,
            "busy": False,
            "joints": list(self.q),
            "joint_velocities": [0.0] * 6,
            "tcp_posture": fk(self.q, self.tcp_offset),
            "robot_mode": 7,
            "robot_mode_name": "RUNNING",
            "safety_status": 1,
            "safety_status_name": "NORMAL",
            "digital_inputs": 0,
            "digital_outputs": self.digital_outputs,
        }

    def joints(self) -> list[float]:
        return list(self.q)

    def tcp_posture(self) -> list[float]:
        return fk(self.q, self.tcp_offset)

    def info(self) -> dict:
        """The cell, as the server reports it: ``tcp_offset``, ``limits``, camera, slots."""
        return {
            "backend": "team-sim",
            "tcp_offset": self.tcp_offset,
            "limits": copy.deepcopy(self.lim),
            "camera_mount": self.cfg["camera"].get("mount"),
            "gripper": copy.deepcopy(self.cfg["gripper"]),
            "slots": [],
        }

    def points(self) -> list[dict]:
        return copy.deepcopy(self._points)

    def motion(self) -> dict | None:
        return self.last_result

    def stop(self) -> None:
        self.log.append(("stop", None))

    def gripper(
        self,
        action: str,
        width_mm: float | None = None,
        force_n: float | None = None,
        speed_pct: float | None = None,
        internal: bool = False,
    ) -> dict:
        """
        The gripper, as on the cell: an OnRobot 2FG7. ``"open"`` (widest), ``"close"``
        (narrowest, or stops on ``part_width_mm``), ``"move"`` to ``width_mm``. Refuses what
        the server refuses: width outside the range, force outside 20 N to
        ``gripper.force_max``, speed outside 10-100 %.
        """
        g = self.cfg["gripper"]
        if not g.get("enabled"):
            raise _refuse("no gripper on this cell", 404)
        if g.get("type", "digital_output") == "twofg":
            return self._twofg(g, action, width_mm, force_n, speed_pct, internal)
        if action not in ("open", "close"):
            raise _refuse("gripper action must be 'open' or 'close'")
        if width_mm is not None or force_n is not None or speed_pct is not None or internal:
            raise _refuse("width, force, speed and internal need a 2FG7 (gripper.type twofg)")
        value = bool(g["close_value"]) if action == "close" else not g["close_value"]
        bit = 1 << (int(g["pin"]) + (16 if g["output"] == "tool" else 0))
        self.digital_outputs = (
            (self.digital_outputs | bit) if value else (self.digital_outputs & ~bit)
        )
        if self.realtime:
            time.sleep(g.get("settle_s", 0.5))
        self.log.append(("gripper", action))
        return {
            "status": "done",
            "action": action,
            "confirmed": True,
            "duration_s": g.get("settle_s", 0.5),
            "urscript": "(team sim: nothing sent)",
        }

    def _twofg(self, g, action, width_mm, force_n, speed_pct, internal) -> dict:
        if action not in ("open", "close", "move"):
            raise _refuse("gripper action must be 'open', 'close' or 'move'")
        if (action == "move") != (width_mm is not None):
            raise _refuse("'move' needs width_mm; 'open' and 'close' take none")
        force = float(g.get("force_default", 40) if force_n is None else force_n)
        f_hi = min(float(g.get("force_max", 80)), TWOFG_FORCE_HW_MAX_N)
        if not TWOFG_FORCE_MIN_N <= force <= f_hi:
            raise _refuse(
                f"force {force:g} N is outside {TWOFG_FORCE_MIN_N:g}-{f_hi:g} N (gripper.force_max)"
            )
        speed = float(g.get("speed_default", 50) if speed_pct is None else speed_pct)
        if not 10 <= speed <= 100:
            raise _refuse(f"speed {speed:g} % is outside 10-100 %")
        offset = TWOFG_INTERNAL_OFFSET_MM if internal else 0.0
        lo, hi = TWOFG_RANGE_MM[0] + offset, TWOFG_RANGE_MM[1] + offset
        if action == "move":
            if not lo <= width_mm <= hi:
                raise _refuse(f"width {width_mm} mm is outside {lo}-{hi} mm")
        else:
            width_mm = hi if action == "open" else lo
        target = width_mm - offset  # as an external width
        stop_at, holding = target, False
        part = self.part_width_mm
        if part is not None and not internal and target < part <= self.gripper_width_mm:
            stop_at, holding = part, True  # closing onto the part
        duration = 0.2 + abs(stop_at - self.gripper_width_mm) / (
            TWOFG_MM_PER_S_AT_100 * speed / 100
        )
        if self.realtime:
            time.sleep(duration)
        self.gripper_width_mm = stop_at
        self.gripper_holding = holding
        self.gripper_force_n = round(force) if holding else 0
        self.log.append(("gripper", action))
        return {
            "status": "done",
            "action": action,
            "target_mm": width_mm,
            "duration_s": round(duration, 3),
            **self.gripper_state(),
        }

    def gripper_state(self) -> dict:
        """2FG7: ``width_mm``, ``grip_detected``, ``force_n``, ``busy``, ``error``, ranges."""
        g = self.cfg["gripper"]
        if not g.get("enabled"):
            raise _refuse("no gripper on this cell", 404)
        if g.get("type", "digital_output") != "twofg":
            bit = int(g["pin"]) + (16 if g["output"] == "tool" else 0)
            closed = bool((self.digital_outputs >> bit) & 1) == bool(g["close_value"])
            return {"type": "digital_output", "closed": closed}
        lo, hi = TWOFG_RANGE_MM
        off = TWOFG_INTERNAL_OFFSET_MM
        return {
            "type": "twofg",
            "name": "2FG7 (team sim)",
            "busy": False,
            "grip_detected": self.gripper_holding,
            "error": None,
            "width_mm": round(self.gripper_width_mm, 1),
            "internal_width_mm": round(self.gripper_width_mm + off, 1),
            "external_range_mm": [lo, hi],
            "internal_range_mm": [lo + off, hi + off],
            "force_n": self.gripper_force_n,
        }

    # ------------------------------------------------------------- motions

    def move_joints(self, joints, speed=None, acc=None, wait: bool = True) -> dict:
        v, a = self._speed(speed, acc, linear=False)
        self._check_joint_motion(self.q, joints)
        self.log.append(("joints", list(joints)))
        return self._arrive(joints, _duration(_dist(self.q, joints), v, a))

    def move_posture(self, posture, linear=False, speed=None, acc=None, wait: bool = True) -> dict:
        v, a = self._speed(speed, acc, linear=linear)
        self._check_posture(posture)
        if linear:
            goal = self._check_line(posture)
            length = float(np.linalg.norm(np.subtract(posture[:3], self.tcp_posture()[:3])))
            duration = _duration(length, v, a)
        else:
            goal = ik(posture, self.q, self.tcp_offset)
            if goal is None:
                raise _refuse("no IK solution near the current joints for this posture")
            self._check_joint_motion(self.q, goal)
            duration = _duration(_dist(self.q, goal), v, a)
        self.log.append(("posture_l" if linear else "posture_j", list(posture)))
        return self._arrive(goal, duration)

    def move_path(self, waypoints, speed=None, acc=None, blend=0.0, wait: bool = True) -> dict:
        if not waypoints:
            raise _refuse("path has no waypoints")
        if not 0 <= blend <= 0.2:
            raise _refuse("blend radius must be in [0, 0.2] m")
        v, a = self._speed(speed, acc, linear=False)
        q, duration = self.q, 0.0
        for wp in waypoints:
            self._check_joint_motion(q, wp)
            duration += _duration(_dist(q, wp), v, a)
            q = wp
        self.log.append(("path", [list(w) for w in waypoints]))
        return self._arrive(waypoints[-1], duration)

    def run_trajectory(self, times, positions, wait: bool = True) -> dict:
        lim = self.lim
        if len(times) != len(positions) or len(times) < 2:
            raise _refuse("trajectory needs >= 2 points and one time per point")
        if any(t1 <= t0 for t0, t1 in zip(times, times[1:], strict=False)):
            raise _refuse("trajectory times must be strictly increasing")
        if times[-1] - times[0] > lim["trajectory_max_duration_s"]:
            raise _refuse(f"trajectory longer than {lim['trajectory_max_duration_s']} s")
        dev = _dist(positions[0], self.q)
        if dev > lim["trajectory_start_tolerance_rad"]:
            raise _refuse(
                f"trajectory starts {dev:.3f} rad away from the robot "
                f"(max {lim['trajectory_start_tolerance_rad']}); move to its first point first"
            )
        for i, q in enumerate(positions):
            self._check_joints(q, f"point {i}")
            self._check_posture(fk(q, self.tcp_offset), f"point {i}")
            if i:
                speed = _dist(q, positions[i - 1]) / (times[i] - times[i - 1])
                if speed > lim["joint_speed_max"] * 1.001:
                    raise _refuse(
                        f"segment {i - 1}->{i}: joint speed {speed:.2f} rad/s > "
                        f"{lim['joint_speed_max']}"
                    )
        self.log.append(("trajectory", (list(times), [list(q) for q in positions])))
        return self._arrive(positions[-1], times[-1] - times[0])

    def go_to_point(self, name: str, speed=None) -> dict:
        for p in self._points:
            if p["name"] == name:
                self.log.append(("point", name))
                return self.move_joints(p["joints"], speed=speed)
        raise _refuse(f"no point named {name!r}", 404)

    # ------------------------------------------------------------- camera

    def rgbd(self) -> dict:
        if self._frames:
            frame = copy.deepcopy(self._frames[self._frame_i % len(self._frames)])
            self._frame_i += 1
            return frame  # with the robot posture recorded at capture, not the sim's
        return self._synthetic_frame()

    # ------------------------------------------------------------- internals

    def _arrive(self, goal, duration: float) -> dict:
        if self.realtime:
            time.sleep(duration)
        self.q = [float(v) for v in goal]
        self.last_result = {
            "status": "arrived",
            "reason": None,
            "message": "",
            "duration_s": round(duration, 3),
            "final_joints": list(self.q),
            "final_tcp_posture": self.tcp_posture(),
            "urscript": "(team sim: nothing sent)",
        }
        return self.last_result

    def _speed(self, v, a, linear: bool) -> tuple[float, float]:
        kind = "linear" if linear else "joint"
        v = self.lim[f"{kind}_speed_default"] if v is None else v
        a = self.lim[f"{kind}_acc_default"] if a is None else a
        v_max, a_max = self.lim[f"{kind}_speed_max"], self.lim[f"{kind}_acc_max"]
        if not 0 < v <= v_max:
            raise _refuse(f"{kind} speed {v} must be in (0, {v_max}]")
        if not 0 < a <= a_max:
            raise _refuse(f"{kind} acceleration {a} must be in (0, {a_max}]")
        return v, a

    def _check_joints(self, q, what: str = "target") -> None:
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise _refuse(f"{what}: need 6 finite joint values (rad), got {q}")
        for i, (v, lo, hi) in enumerate(zip(q, self.q_min, self.q_max, strict=True)):
            if not lo <= v <= hi:
                raise _refuse(
                    f"{what}: joint {i + 1} = {math.degrees(v):.1f} deg is outside "
                    f"[{math.degrees(lo):.0f}, {math.degrees(hi):.0f}] deg"
                )

    def _check_posture(self, posture, what: str = "target") -> None:
        if len(posture) != 6 or not all(math.isfinite(v) for v in posture):
            raise _refuse(f"{what}: need a posture [x, y, z, rx, ry, rz], got {posture}")
        for axis, v in zip("xyz", posture[:3], strict=True):
            lo, hi = self.lim["workspace"][axis]
            if not lo <= v <= hi:
                raise _refuse(
                    f"{what}: TCP {axis} = {v:.3f} m is outside the workspace [{lo}, {hi}] m"
                )

    def _check_joint_motion(self, start, goal, steps: int = 30) -> None:
        self._check_joints(goal)
        s, g = np.asarray(start, float), np.asarray(goal, float)
        for k in range(steps + 1):
            q = s + (g - s) * k / steps
            self._check_posture(fk(q, self.tcp_offset), f"on the way ({k}/{steps})")

    def _check_line(self, posture, steps: int = 30) -> list[float]:
        """Joints along a straight TCP line; refuses singularities and joint limits."""
        t0, t1 = posture_to_matrix(self.tcp_posture()), posture_to_matrix(posture)
        r_rel = matrix_to_rotvec(t0[:3, :3].T @ t1[:3, :3])
        q = list(self.q)
        for k in range(1, steps + 1):
            s = k / steps
            t = np.eye(4)
            t[:3, 3] = t0[:3, 3] + s * (t1[:3, 3] - t0[:3, 3])
            t[:3, :3] = t0[:3, :3] @ rotvec_to_matrix(s * r_rel)
            nxt = ik(matrix_to_posture(t), q, self.tcp_offset)
            if nxt is None or _dist(q, nxt) > 0.3:
                raise _refuse("straight line passes a singularity or has no IK solution")
            self._check_joints(nxt, f"on the line ({k}/{steps})")
            q = nxt
        return q

    def _synthetic_frame(self) -> dict:
        cam = self.cfg["camera"]
        w, h = cam.get("width", 1280), cam.get("height", 720)
        yy, xx = np.mgrid[0:h, 0:w]
        color = np.full((h, w, 3), 90, np.uint8)
        depth = np.full((h, w), 800, np.uint16)  # table 0.8 m away
        box = (abs(xx - w / 2) < w / 8) & (abs(yy - h / 2) < h / 6)
        depth[box] = 650  # the object's top, 0.65 m
        color[box] = (200, 200, 200)
        return {
            "color": color,
            "depth": depth,
            "depth_scale": 0.001,
            "intrinsics": {
                "width": w,
                "height": h,
                "fx": 0.9 * w,
                "fy": 0.9 * w,
                "cx": w / 2,
                "cy": h / 2,
                "model": "brown_conrady",
                "distortion": [0.0] * 5,
            },
            "joints": list(self.q),
            "tcp_posture": self.tcp_posture(),
            "flange_posture": fk(self.q),
            "camera_mount": cam.get("mount"),
            "extrinsics": cam.get("extrinsics"),
            "timestamp": time.time(),
        }


# ---------------------------------------------------------------- helpers


def _dist(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _duration(dist: float, v: float, a: float) -> float:
    if dist <= 0:
        return 0.0
    if dist < v * v / a:
        return 2.0 * math.sqrt(dist / a)
    return dist / v + v / a


def _load_config(config) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config is None:
        return cfg
    if not isinstance(config, dict):
        import yaml

        config = yaml.safe_load(Path(config).read_text())
    for section in cfg:
        if isinstance(config.get(section), dict):
            cfg[section].update(config[section])
    return cfg


def _load_points(points) -> list[dict]:
    if points is None:
        return copy.deepcopy(DEFAULT_POINTS)
    if isinstance(points, list):
        return copy.deepcopy(points)
    text = Path(points).read_text()
    if Path(points).suffix.lower() == ".json":  # "Save points (JSON)" in the GUI
        return json.loads(text)["points"]
    import yaml

    return (yaml.safe_load(text) or {}).get("points") or []


def _load_replay(folder) -> list[dict]:
    """Frames saved with the GUI's *Save frame*: <stem>_color.png, _depth.png, _meta.json."""
    from PIL import Image

    frames = []
    for meta_file in sorted(Path(folder).glob("*_meta.json")):
        stem = meta_file.name[: -len("_meta.json")]
        color, depth = (
            meta_file.with_name(f"{stem}_color.png"),
            meta_file.with_name(f"{stem}_depth.png"),
        )
        if not (color.exists() and depth.exists()):
            continue
        frame = json.loads(meta_file.read_text())
        frame["color"] = np.array(Image.open(color).convert("RGB"))
        frame["depth"] = np.array(Image.open(depth))
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no *_meta.json + *_color.png + *_depth.png in {folder}")
    return frames
