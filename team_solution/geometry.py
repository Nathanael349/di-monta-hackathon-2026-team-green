"""
Small geometry helpers: postures, pixels -> 3D points, camera -> robot base.

A posture is ``[x, y, z, rx, ry, rz]``: metres and a rotation vector (axis * angle,
rad), as the robot and the hardware server use it.
"""

from __future__ import annotations

import math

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


_DH = [(a, math.cos(alpha), math.sin(alpha), d) for a, alpha, d in UR20_DH]


def _chain(q, tool=None) -> tuple[np.ndarray, np.ndarray]:
    """``fk_matrix`` (times ``tool``, 4x4) and its Jacobian (6x6: the end's velocity and angular
    velocity, base frame, per joint), in one pass. Joint i turns about z of frame i - 1 (standard
    DH): its column is ``z x (p_end - p)`` and ``z``. Plain floats: IK calls this ~10^4 times a
    pose, and numpy's small arrays made it 6x slower."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    px = py = pz = 0.0
    axes = []  # (z, p) of each joint's axis
    for (a, ca, sa, d), qi in zip(_DH, q):
        axes.append((r02, r12, r22, px, py, pz))
        ct, st = math.cos(qi), math.sin(qi)
        # times [[ct, -st ca, st sa, a ct], [st, ct ca, -ct sa, a st], [0, sa, ca, d]]
        b01, b02, b03 = -st * ca, st * sa, a * ct
        b11, b12, b13 = ct * ca, -ct * sa, a * st
        px, py, pz = (r00 * b03 + r01 * b13 + r02 * d + px,
                      r10 * b03 + r11 * b13 + r12 * d + py,
                      r20 * b03 + r21 * b13 + r22 * d + pz)  # fmt: skip
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
            r00 * ct + r01 * st, r00 * b01 + r01 * b11 + r02 * sa, r00 * b02 + r01 * b12 + r02 * ca,
            r10 * ct + r11 * st, r10 * b01 + r11 * b11 + r12 * sa, r10 * b02 + r11 * b12 + r12 * ca,
            r20 * ct + r21 * st, r20 * b01 + r21 * b11 + r22 * sa, r20 * b02 + r21 * b12 + r22 * ca,
        )  # fmt: skip
    t = np.array([[r00, r01, r02, px], [r10, r11, r12, py], [r20, r21, r22, pz], [0, 0, 0, 1.0]])
    if tool is not None:
        t = t @ tool
    ex, ey, ez = t[0, 3], t[1, 3], t[2, 3]
    jac = np.array([[zy * (ez - oz) - zz * (ey - oy), zz * (ex - ox) - zx * (ez - oz),
                     zx * (ey - oy) - zy * (ex - ox), zx, zy, zz]
                    for zx, zy, zz, ox, oy, oz in axes]).T  # fmt: skip
    return t, jac


def ik(posture, seed, tcp_offset=None, iterations: int = 300) -> list[float] | None:
    """Numerical IK (damped least squares): the solution nearest ``seed``, or None. The Jacobian
    is exact (``_chain``); it was by finite differences, 7 FKs a step: the same solutions
    (within 4e-6 rad on 1500 poses), 6.6x faster."""
    target = posture_to_matrix(posture)
    tool = posture_to_matrix(tcp_offset) if tcp_offset is not None else None
    q = np.array(seed, dtype=float)
    damp = 1e-3 * np.eye(6)
    for _ in range(iterations):
        cur, jac = _chain(q, tool)
        err = np.concatenate(
            [target[:3, 3] - cur[:3, 3], matrix_to_rotvec(target[:3, :3] @ cur[:3, :3].T)]
        )
        if np.linalg.norm(err) < 1e-6:
            return [float(v) for v in q]
        step = jac.T @ np.linalg.solve(jac @ jac.T + damp, err)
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
