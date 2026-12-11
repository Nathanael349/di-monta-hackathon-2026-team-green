"""
Small geometry helpers: postures, pixels -> 3D points, camera -> robot base.

A posture is ``[x, y, z, rx, ry, rz]``: metres and a rotation vector (axis * angle,
rad), as the robot and the hardware server use it.
"""

from __future__ import annotations

import numpy as np


def rotvec_to_matrix(rv) -> np.ndarray:
    rv = np.asarray(rv, dtype=float)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.eye(3)
    k = rv / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * (kx @ kx)


def matrix_to_rotvec(r: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos))
    if angle < 1e-9:
        return np.zeros(3)
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])  # 2 sin(angle) a
    if cos < 0.0:
        # past 90 deg sin(angle) -> 0: the skew part is noise over a small number (179.96 deg
        # came out 72 deg). The symmetric part is cos I + (1 - cos) a a^T: the axis from its
        # largest column, its sign from the skew part
        aat = ((r + r.T) / 2.0 - cos * np.eye(3)) / (1.0 - cos)
        i = int(np.argmax(np.diag(aat)))
        axis = aat[:, i] / np.sqrt(max(aat[i, i], 1e-12))
        axis /= np.linalg.norm(axis)
        if axis @ skew < -1e-9:  # at 180 deg either sign is the same turn: largest one +
            axis = -axis
        return axis * angle
    return skew / (2.0 * np.sin(angle)) * angle


def posture_to_matrix(posture) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotvec_to_matrix(posture[3:6])
    t[:3, 3] = posture[:3]
    return t


def matrix_to_posture(t: np.ndarray) -> list[float]:
    return [float(v) for v in (*t[:3, 3], *matrix_to_rotvec(t[:3, :3]))]


def backproject(u: float, v: float, z: float, intrinsics: dict) -> np.ndarray:
    """Pixel ``(u, v)`` at depth ``z`` (m) -> point in the colour camera frame (m)."""
    k = intrinsics
    return np.array([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z])


def depth_at(depth: np.ndarray, depth_scale: float, u: int, v: int, r: int = 5) -> float | None:
    """Median depth (m) of the valid pixels around ``(u, v)``; None if there are none."""
    h, w = depth.shape
    patch = depth[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)]
    valid = patch[patch > 0]  # 0 = no reading
    return float(np.median(valid)) * depth_scale if valid.size >= 5 else None


def camera_to_base(p_cam, frame: dict) -> np.ndarray:
    """
    A point from the camera frame to the robot base frame, using what the server
    sends with every frame (``hw.rgbd()``): ``camera_mount``, ``extrinsics``,
    ``flange_posture``.
    """
    if frame.get("extrinsics") is None:
        raise ValueError("camera not calibrated (extrinsics is None) — ask the organisers")
    t_cam = np.asarray(frame["extrinsics"], dtype=float)
    if frame["camera_mount"] == "wrist":
        t_cam = posture_to_matrix(frame["flange_posture"]) @ t_cam
    return (t_cam @ np.append(np.asarray(p_cam, dtype=float), 1.0))[:3]


# ---------------------------------------------------------------- UR20 kinematics

# (a, alpha, d) per joint — UR20 nominal, standard DH. Gives the FLANGE; add your
# tool's TCP offset. A real arm differs by a few mm (factory calibration): for
# precise targets prefer hw.move_posture (the controller's own IK) and the reported
# tcp_posture.
UR20_DH = (
    (0.0, np.pi / 2, 0.2363),
    (-0.8620, 0.0, 0.0),
    (-0.7287, 0.0, 0.0),
    (0.0, np.pi / 2, 0.2010),
    (0.0, -np.pi / 2, 0.1593),
    (0.0, 0.0, 0.1543),
)


def fk_matrix(joints, tcp_offset=None) -> np.ndarray:
    """4x4 base -> flange (or -> TCP with ``tcp_offset`` [x,y,z,rx,ry,rz])."""
    t = np.eye(4)
    for (a, alpha, d), q in zip(UR20_DH, joints, strict=True):
        ct, st, ca, sa = np.cos(q), np.sin(q), np.cos(alpha), np.sin(alpha)
        t = t @ np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    return t @ posture_to_matrix(tcp_offset) if tcp_offset is not None else t


def fk(joints, tcp_offset=None) -> list[float]:
    """Posture ``[x, y, z, rx, ry, rz]`` of the flange (or TCP) for joints in rad."""
    return matrix_to_posture(fk_matrix(joints, tcp_offset))


def ik(posture, seed, tcp_offset=None, iterations: int = 300) -> list[float] | None:
    """Numerical IK (damped least squares): the solution nearest ``seed``, or None."""
    target = posture_to_matrix(posture)
    q = np.array(seed, dtype=float)
    for _ in range(iterations):
        cur = fk_matrix(q, tcp_offset)
        err = np.concatenate(
            [target[:3, 3] - cur[:3, 3], matrix_to_rotvec(target[:3, :3] @ cur[:3, :3].T)]
        )
        if np.linalg.norm(err) < 1e-6:
            return [float(v) for v in q]
        jac = np.zeros((6, 6))
        for i in range(6):
            dq = q.copy()
            dq[i] += 1e-6
            t2 = fk_matrix(dq, tcp_offset)
            jac[:3, i] = (t2[:3, 3] - cur[:3, 3]) / 1e-6
            jac[3:, i] = matrix_to_rotvec(t2[:3, :3] @ cur[:3, :3].T) / 1e-6
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), err)
        q += np.clip(step, -0.2, 0.2)
    return None


def relative_posture(posture, delta, frame: str = "base") -> list[float]:
    """
    ``posture`` moved by ``delta`` = ``[dx, dy, dz]`` or ``[dx, dy, dz, drx, dry, drz]``
    (m, rotation vector in rad).

    * ``frame="base"``: translate along the robot base axes; rotate about base axes,
      around the TCP (the TCP position stays).
    * ``frame="tool"``: translate and rotate in the TCP's own frame, e.g.
      ``[0, 0, 0.02]`` = 2 cm along the tool's z axis (approach / retract).
    """
    d = list(delta) + [0.0] * (6 - len(delta))
    t = posture_to_matrix(posture)
    if frame == "tool":
        return matrix_to_posture(t @ posture_to_matrix(d))
    if frame != "base":
        raise ValueError("frame must be 'base' or 'tool'")
    out = np.eye(4)
    out[:3, :3] = rotvec_to_matrix(d[3:]) @ t[:3, :3]
    out[:3, 3] = t[:3, 3] + np.asarray(d[:3])
    return matrix_to_posture(out)
