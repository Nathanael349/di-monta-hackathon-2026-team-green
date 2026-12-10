import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/center_detector"))

import project_labels as pl  # noqa: E402

from team_solution.geometry import matrix_to_posture  # noqa: E402

INTR = {
    "fx": 645.0,
    "fy": 644.0,
    "cx": 640.0,
    "cy": 360.0,
    "width": 1280,
    "height": 720,
    "distortion": [-0.056, 0.064, -0.0004, 0.00045, -0.021],
}


def looking_at(target, eye):
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    t[:3, 3] = eye
    return t


def test_projected_pixels_triangulate_back_to_the_point():
    part = np.array([0.4, -1.1, 1.05])
    mount = np.eye(4)
    mount[:3, 3] = [-0.076, 0.012, 0.012]  # camera off the flange, as on the cell
    obs = []
    for eye in ([0.3, -0.5, 1.0], [0.6, -0.55, 1.2], [0.1, -0.6, 0.9]):
        cam = looking_at(part, np.array(eye))
        flange = cam @ np.linalg.inv(mount)
        meta = {
            "intrinsics": INTR,
            "flange_posture": matrix_to_posture(flange),
            "extrinsics": mount.tolist(),
            "camera_mount": "wrist",
        }
        uv = pl.project(part, meta)
        assert uv is not None and abs(uv[0] - 640) < 2 and abs(uv[1] - 360) < 2  # straight ahead
        obs.append((meta, uv, None))
    p, err = pl.triangulate(obs)
    assert np.linalg.norm(p - part) < 1e-3 and max(err) < 0.1


def test_point_behind_the_camera_is_not_labelled():
    meta = {
        "intrinsics": INTR,
        "flange_posture": [0, 0, 0, 0, 0, 0],
        "extrinsics": np.eye(4).tolist(),
        "camera_mount": "wrist",
    }
    assert pl.project([0, 0, -0.5], meta) is None
