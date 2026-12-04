"""
Python client for the hardware server — standard library + numpy only.

    from team_solution.hw_client import HardwareClient
    hw = HardwareClient("http://localhost:8080")
    print(hw.state()["joints"])
    hw.move_joints([0, -1.57, 1.57, -1.57, -1.57, 0], speed=0.3)
    rgbd = hw.rgbd()          # dict: color, depth, intrinsics, depth_scale, joints ...

Every move blocks until the robot has arrived (or failed) and returns the result
dict; it raises ``HardwareError`` if the server refused the request (limits,
busy, robot not ready) — then nothing was sent to the robot.

Copy of ``hardware_os/client.py`` from the hardware repository. Do not edit it here:
``make update-hw`` replaces it with the organisers' newest version.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import numpy as np

# Raised by the organisers whenever the server gains or changes a call. `make slot-start`
# warns when a team's copy is older; the team updates with `make update-hw`.
CLIENT_VERSION = "1.2.0"


class HardwareError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


class HardwareClient:
    def __init__(self, url: str = "http://localhost:8080", timeout: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------- robot state

    def state(self) -> dict:
        """joints (rad), tcp_posture [x,y,z,rx,ry,rz], robot_mode_name, safety_status_name ..."""
        return self._get("/api/state")

    def joints(self) -> list[float]:
        return self.state()["joints"]

    def tcp_posture(self) -> list[float]:
        return self.state()["tcp_posture"]

    # ------------------------------------------------------------- motions

    def move_joints(
        self,
        joints: list[float],
        speed: float | None = None,
        acc: float | None = None,
        wait: bool = True,
    ) -> dict:
        """Joint-space move to joint angles in **radians**."""
        return self._post(
            "/api/move/joints", {"joints": joints, "speed": speed, "acc": acc, "wait": wait}
        )

    def move_posture(
        self,
        posture: list[float],
        linear: bool = False,
        speed: float | None = None,
        acc: float | None = None,
        wait: bool = True,
    ) -> dict:
        """TCP to ``[x, y, z, rx, ry, rz]`` (base frame, m, rotation vector)."""
        body = {"posture": posture, "linear": linear, "speed": speed, "acc": acc, "wait": wait}
        return self._post("/api/move/posture", body)

    def move_path(
        self,
        waypoints: list[list[float]],
        speed: float | None = None,
        acc: float | None = None,
        blend: float = 0.0,
        wait: bool = True,
    ) -> dict:
        """Visit joint waypoints (rad) without stopping in between (blend in m)."""
        body = {"waypoints": waypoints, "speed": speed, "acc": acc, "blend": blend, "wait": wait}
        return self._post("/api/move/path", body)

    def run_trajectory(
        self, times: list[float], positions: list[list[float]], wait: bool = True
    ) -> dict:
        """Follow ``positions[i]`` (rad) at ``times[i]`` (s); starts where the robot is."""
        body = {"times": list(times), "positions": [list(q) for q in positions], "wait": wait}
        return self._post("/api/move/trajectory", body)

    def go_to_point(self, name: str, speed: float | None = None) -> dict:
        """Move to a point taught in the GUI."""
        return self._post(f"/api/points/{name}/go", {"speed": speed})

    def info(self) -> dict:
        """The cell: ``tcp_offset``, ``limits``, ``camera_mount``, ``slots`` ..."""
        return self._get("/api/info")

    def points(self) -> list[dict]:
        return self._get("/api/points")

    def motion(self) -> dict | None:
        """Result of the last motion (useful with ``wait=False``)."""
        return self._get("/api/motion")

    def gripper(
        self,
        action: str,
        width_mm: float | None = None,
        force_n: float | None = None,
        speed_pct: float | None = None,
        internal: bool = False,
    ) -> dict:
        """
        ``"open"``, ``"close"``, or (OnRobot 2FG7) ``"move"`` to ``width_mm``. Returns after the
        fingers have stopped. 2FG7: the result has ``width_mm`` and ``grip_detected``; it stops
        early on a part, holding it with ``force_n`` (default and maximum in the config).
        """
        body = {"action": action, "internal": internal}
        for k, v in (("width_mm", width_mm), ("force_n", force_n), ("speed_pct", speed_pct)):
            if v is not None:
                body[k] = v
        return self._post("/api/gripper", body)

    def gripper_state(self) -> dict:
        """2FG7: ``width_mm``, ``grip_detected``, ``force_n``, ``busy``, ``error``, ranges."""
        return self._get("/api/gripper")

    def stop(self) -> None:
        self._post("/api/stop", {})

    # ------------------------------------------------------------- camera

    def rgbd(self) -> dict:
        """
        Newest camera frame + robot state at that moment:
        ``color`` HxWx3 uint8 RGB, ``depth`` HxW uint16 (x depth_scale = m, 0 = none),
        ``intrinsics``, ``depth_scale``, ``joints``, ``tcp_posture``, ``extrinsics``,
        ``camera_mount``, ``timestamp``.
        """
        raw = self._request("GET", "/api/camera/rgbd", None, raw=True)
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            out = json.loads(str(npz["meta"]))
            out["color"], out["depth"] = npz["color"], npz["depth"]
        return out

    # ------------------------------------------------------------- plumbing

    def _get(self, path: str):
        return self._request("GET", path, None)

    def _post(self, path: str, body: dict):
        return self._request("POST", path, body)

    def _request(self, method: str, path: str, body: dict | None, raw: bool = False):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("detail", detail)
            except ValueError:
                pass
            raise HardwareError(exc.code, str(detail)) from None
        return payload if raw else json.loads(payload)
