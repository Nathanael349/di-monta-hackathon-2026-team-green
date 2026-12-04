"""
Motion planning: from where the robot is to where the task needs it.

Two outputs the hardware server accepts (see the hardware repo's docs/motion_commands.md):

* a **path**: joint waypoints, no timing          -> ``hw.move_path(waypoints)``
* a **trajectory**: ``(times, positions)``         -> ``hw.run_trajectory(times, positions)``

TODO(team): plug in your planner (collision checking, IK, optimisation ...). The example
below is a time-optimal-ish straight line in joint space with a trapezoidal profile.
"""

from __future__ import annotations

import numpy as np

JOINT_SPEED_MAX = 1.0  # rad/s — the server's cap; stay below it
JOINT_ACC_MAX = 1.4  # rad/s^2 — not checked by the server: your responsibility


def joint_line_trajectory(
    q_start,
    q_goal,
    v_max: float = 0.5,
    a_max: float = 1.0,
    dt: float = 0.02,
) -> tuple[list[float], list[list[float]]]:
    """
    Straight line in joint space, trapezoidal speed profile, starts and ends at rest.
    Returns ``(times, positions)`` for ``hw.run_trajectory``.
    """
    q0, q1 = np.asarray(q_start, float), np.asarray(q_goal, float)
    dist = float(np.max(np.abs(q1 - q0)))
    if dist < 1e-9:
        return [0.0, dt], [q0.tolist(), q1.tolist()]
    t_acc = v_max / a_max
    if dist < v_max * t_acc:  # never reaches v_max: triangular profile
        t_acc = np.sqrt(dist / a_max)
        v_max = a_max * t_acc
    total = 2 * t_acc + (dist - v_max * t_acc) / v_max
    times = np.arange(0.0, total, dt)
    times = np.append(times, total)

    def s(t: float) -> float:  # distance travelled along the line, 0..dist
        if t < t_acc:
            return 0.5 * a_max * t * t
        if t > total - t_acc:
            return dist - 0.5 * a_max * (total - t) ** 2
        return 0.5 * a_max * t_acc * t_acc + v_max * (t - t_acc)

    positions = [(q0 + (q1 - q0) * s(t) / dist).tolist() for t in times]
    return times.tolist(), positions


def max_joint_speed(times, positions) -> float:
    """The fastest joint between two samples (rad/s) — check before sending."""
    q, t = np.asarray(positions), np.asarray(times)
    return float(np.max(np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]))


def postures_to_joint_trajectory(
    times, postures, seed, tcp_offset=None, max_step_rad: float = 0.3
) -> tuple[list[float], list[list[float]]]:
    """
    A Cartesian trajectory (TCP postures over time — e.g. a Cartesian DMP rollout) to
    a joint trajectory for ``hw.run_trajectory``: IK per sample, each seeded with the
    previous one, so the arm stays on one branch.

    ``seed``: the current joints (``hw.joints()``); ``tcp_offset``: ``hw.info()["tcp_offset"]``.
    Raises ``ValueError`` where IK fails or the solution jumps (a singularity).
    Uses the nominal UR20 kinematics: on the real arm, expect a few mm of error.
    """
    from team_solution.geometry import ik

    q, positions = list(seed), []
    for i, p in enumerate(postures):
        nxt = ik(p, q, tcp_offset)
        if nxt is None:
            raise ValueError(f"sample {i}: no IK solution near the previous sample")
        if max(abs(a - b) for a, b in zip(nxt, q, strict=True)) > max_step_rad:
            raise ValueError(f"sample {i}: IK solution jumps (singularity?)")
        positions.append(nxt)
        q = nxt
    return list(times), positions
