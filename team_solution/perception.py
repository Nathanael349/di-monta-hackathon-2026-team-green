"""
Perception: find what the task needs in a camera frame.

TODO(team): replace ``detect`` with your recognition (classical CV, a trained model ...).
Keep the interface: frame in, list of ``Detection`` out. Then ``task.py`` does not change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from team_solution.geometry import backproject, camera_to_base, depth_at


@dataclass
class Detection:
    label: str
    u: int  # pixel column in the colour image
    v: int  # pixel row
    score: float
    point_cam: np.ndarray | None = None  # m, colour camera frame
    point_base: np.ndarray | None = None  # m, robot base frame


def detect(frame: dict) -> list[Detection]:
    """
    Example only: the centre of the nearest region in the depth image (everything
    within 2 cm of the closest valid reading).

    ``frame`` is what ``hw.rgbd()`` returns (color, depth, intrinsics, depth_scale ...).
    """
    depth = frame["depth"]
    valid = depth > 0
    if not valid.any():
        return []
    closest = depth[valid].min()
    near = valid & (depth <= closest + 0.02 / frame["depth_scale"])
    vs, us = np.nonzero(near)
    return [Detection("nearest", int(us.mean()), int(vs.mean()), 1.0)]


def locate(detections: list[Detection], frame: dict) -> list[Detection]:
    """Add 3D positions (camera frame, and base frame if the camera is calibrated)."""
    for d in detections:
        z = depth_at(frame["depth"], frame["depth_scale"], d.u, d.v)
        if z is None:
            continue  # detected, but not located: keep it, report it
        d.point_cam = backproject(d.u, d.v, z, frame["intrinsics"])
        if frame.get("extrinsics") is not None:
            d.point_base = camera_to_base(d.point_cam, frame)
    return detections
