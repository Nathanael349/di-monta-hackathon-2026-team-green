"""
Joint trajectories from ROS / MoveIt to the hardware interface, without importing ROS.

MoveIt sends a ``JointTrajectory``: joint names in any order, ``time_from_start`` per point.
``hw.run_trajectory(times, positions)`` wants our joint order and times in seconds.
The ROS bridge (``ros2_ws/src/team_green_ros``) only converts messages and calls these.
"""

from __future__ import annotations

import numpy as np

# Our joint order (``hw.joints()``) with the UR ROS joint names.
JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def reorder(names, positions) -> list[list[float]]:
    """Points given in the order of ``names`` -> points in ``JOINT_NAMES`` order."""
    missing = set(JOINT_NAMES) - set(names)
    if missing:
        raise ValueError(f"trajectory lacks joints {sorted(missing)}")
    index = [list(names).index(n) for n in JOINT_NAMES]
    return [[float(p[i]) for i in index] for p in positions]


def to_hw_trajectory(
    times, positions, time_scale: float = 1.0
) -> tuple[list[float], list[list[float]]]:
    """
    Start at t = 0, stretch every time by ``time_scale`` (>= 1 slows down), and drop points
    that do not advance in time. Returns ``(times, positions)`` for ``hw.run_trajectory``.
    """
    if time_scale < 1.0:
        raise ValueError("time_scale < 1 would speed the trajectory up; use >= 1")
    if len(times) != len(positions) or len(times) < 2:
        raise ValueError("trajectory needs >= 2 points and one time per point")
    t0 = float(times[0])
    out_t, out_q = [0.0], [list(map(float, positions[0]))]
    for t, q in zip(times[1:], positions[1:], strict=True):
        t = (float(t) - t0) * time_scale
        if t > out_t[-1] + 1e-6:
            out_t.append(t)
            out_q.append(list(map(float, q)))
    if len(out_t) < 2:
        raise ValueError("trajectory has no duration")
    return out_t, out_q


END_HOLD = 0.3  # s: team_solution.knob.TRAJ_HOLD


def held_end(times, positions, hold: float = END_HOLD) -> tuple[list[float], list[list[float]]]:
    """The last point held ``hold`` s more. REAL 14.12.: servoj lags, and at the last point the
    server's stopj left the arm ~0.002 rad short: "failed stalled" on every move without it."""
    return [*map(float, times), float(times[-1]) + hold], [
        *map(list, positions),
        list(positions[-1]),
    ]


def sample(times, positions, t: float) -> list[float]:
    """Joint positions at time ``t``, linear between points, held at both ends."""
    q = np.asarray(positions, float)
    return [float(np.interp(t, times, q[:, j])) for j in range(q.shape[1])]
