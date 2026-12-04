"""
The task, step by step: look -> perceive -> plan -> act.

TODO(team): adapt the steps to the hackathon task (recognise, open, remove ...).
Every robot call returns a result; check ``status == "arrived"`` before going on.
"""

from __future__ import annotations

import logging

from team_solution import perception, planning
from team_solution.hw_client import HardwareClient

log = logging.getLogger(__name__)

HOME = "home"  # point taught by the organisers
VIEW = "view_1"  # point from which the camera sees the object (organisers / your own)


class TaskError(RuntimeError):
    pass


def check(result: dict, what: str) -> dict:
    if result.get("status") != "arrived":
        raise TaskError(
            f"{what}: {result.get('status')} {result.get('reason')} {result.get('message', '')}"
        )
    log.info("%s: arrived in %.1f s", what, result["duration_s"])
    return result


def run(hw: HardwareClient, dry_run: bool = False) -> list[perception.Detection]:
    # 1. look
    check(hw.go_to_point(HOME), "home")
    check(hw.go_to_point(VIEW), "view")
    frame = hw.rgbd()  # taken at rest

    # 2. perceive
    detections = perception.locate(perception.detect(frame), frame)
    for d in detections:
        base = None if d.point_base is None else d.point_base.round(3)
        log.info("detected %s at pixel (%d, %d), base %s", d.label, d.u, d.v, base)
    if dry_run:
        check(hw.go_to_point(HOME), "home")
        return detections

    # 3. plan — example: back to home with our own timed trajectory
    home = next(p for p in hw.points() if p["name"] == HOME)["joints"]
    times, positions = planning.joint_line_trajectory(hw.joints(), home, v_max=0.3)
    log.info(
        "trajectory: %.1f s, max %.2f rad/s", times[-1], planning.max_joint_speed(times, positions)
    )

    # 4. act
    check(hw.run_trajectory(times, positions), "trajectory home")
    return detections
