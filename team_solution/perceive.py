"""
The door task's eyes, for the robot (``python -m team_solution.door --perceive``): where the
cabinet really is, and how far the door popped, from the wrist D455's depth. The simulation
doesn't use them: there the CAD's poses and the simulation's truth stand in.

* ``find_cabinet``: the cabinet's CAD fitted to the depth (ICP, ``team_solution.cabinet``) from a
  far view, then again from 0.5 m off the knob: finer as the camera comes closer (the D455 sees
  nothing nearer than 0.4 m)
* ``door_angle``: the door's angle about the found hinge, from the far view
"""

from __future__ import annotations

import logging

import numpy as np

from team_solution import cabinet
from team_solution.door import CELL_FILE, KNOB_SEED, DoorCell, _check, _ik

log = logging.getLogger(__name__)

FAR_VIEW = np.array([0.07, 0.95, 0.55])  # m, base frame, from the door's centre: the whole front
KNOB_VIEW = np.array([-0.25, 0.4, 0.15])  # m, from the knob
FRAMES = 3  # depth frames merged per look


def look(hw, frames: int = FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Depth from where the camera is, as a cloud in the base frame, and ``T_flange_cam``."""
    clouds, t_fc = [], None
    for _ in range(frames):
        frame = hw.rgbd()
        t_fc = cabinet.flange_cam(frame)
        clouds.append(cabinet.depth_cloud(frame, t_flange_cam=t_fc))
    return cabinet.voxel_down(np.vstack(clouds)), t_fc


def _look_at(eye, target, t_flange_cam) -> np.ndarray:
    """Flange pose (4x4) that puts the camera at ``eye``, looking at ``target``, image upright."""
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross([0.0, 0.0, -1.0], z)
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return t @ np.linalg.inv(t_flange_cam)


def _far_view(cell: DoorCell, t_fc) -> list[float]:
    target = cell.door_point(cabinet.DOOR_MIDDLE)
    return _ik([_look_at(target + FAR_VIEW, target, t_fc)], KNOB_SEED)[0]


def find_cabinet(hw, cell: DoorCell, speed: float, confirm) -> tuple[DoorCell, list]:
    """The cell corrected to where the camera sees the cabinet, and the correction (4x4 list)."""
    cad = cabinet.CabinetCad.load(CELL_FILE)
    _, t_fc = look(hw, frames=1)
    q_far = _far_view(cell, t_fc)
    confirm("look at the cabinet")
    _check(hw.move_joints(q_far, speed=speed), "far view")
    cloud, t_fc = look(hw)
    t, rms, frac = cabinet.fit_cabinet(cloud, cad, cell)
    _log_fit("cabinet, far", cell, t, rms, frac)
    knob = cell.moved(t).knob
    q_near = _ik([_look_at(knob + KNOB_VIEW, knob, t_fc)], q_far)[0]
    confirm("look at the knob, close")
    _check(hw.move_joints(q_near, speed=speed), "knob view")
    cloud, _ = look(hw)
    t2, rms, frac = cabinet.fit_cabinet(cloud, cad, cell, t, near=knob)
    moved = np.linalg.norm(cell.moved(t2).knob - knob) * 1000
    _log_fit(f"cabinet, at the knob (knob moved {moved:.1f} mm)", cell, t2, rms, frac)
    return cell.moved(t2), t2.tolist()


def door_angle(hw, cell: DoorCell, speed: float, confirm) -> float:
    """The door's angle (deg) about ``cell``'s hinge, seen from the far view."""
    cad = cabinet.CabinetCad.load(CELL_FILE)
    _, t_fc = look(hw, frames=1)
    confirm("look at the door")
    _check(hw.move_joints(_far_view(cell, t_fc), speed=speed), "door view")
    cloud, _ = look(hw)
    deg, frac = cabinet.fit_door_angle(cloud, cad, cell)
    log.info("door: %.1f deg detected (%.0f %% of the points on it)", deg, frac * 100)
    if deg < 2.0:
        raise ValueError(f"the door is {deg:.1f} deg open: the latch didn't release")
    return deg


def _log_fit(what: str, cell: DoorCell, t, rms: float, frac: float) -> None:
    """How far the door's centre is from where the CAD has it, and how much the cabinet turned."""
    centre = cell.door_point(cabinet.DOOR_MIDDLE)
    moved = (t[:3, :3] @ centre + t[:3, 3] - centre) * 1000
    yaw = np.degrees(np.arctan2(t[1, 0], t[0, 0]))
    log.info("%s: door centre %s mm and turned %.2f deg from the CAD; rms %.1f mm, %.0f %% inliers",
             what, np.round(moved, 1), yaw, rms * 1000, frac * 100)  # fmt: skip
