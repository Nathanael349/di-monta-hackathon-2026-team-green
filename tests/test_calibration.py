"""Hand-eye calibration on synthetic data: we know the true camera mount."""

import numpy as np
import pytest

from team_solution import calibrate
from team_solution import calibration as cal
from team_solution.geometry import camera_to_base, posture_to_matrix

INTR = {"fx": 640.0, "fy": 640.0, "cx": 640, "cy": 360, "width": 1280, "height": 720}
BOARD = cal.Board()
X = posture_to_matrix([0.02, -0.06, 0.10, 0.1, -0.05, 0.3])  # true flange -> camera


def test_detects_board_pose():
    t = posture_to_matrix([-0.12, -0.08, 0.55, 0.3, -0.2, 0.1])
    color, depth = cal.render_board(BOARD, INTR, t)
    found, info = cal.detect_board(color, INTR, BOARD)
    assert info["corners"] == 24 and info["reproj_px"] < 1.0
    mm, deg = cal.compare(t, found)
    assert mm < 3 and deg < 0.5
    frame = {"intrinsics": INTR, "depth": depth, "depth_scale": 0.001}
    assert abs(cal.depth_check(frame, found, BOARD)) < 0.005


def test_no_board_no_pose():
    t, info = cal.detect_board(np.full((720, 1280, 3), 90, np.uint8), INTR, BOARD)
    assert t is None and "corners" in info["why"]


def _views(n=12, seed=0):
    rng = np.random.default_rng(seed)
    flange = [posture_to_matrix([0.5, 0.1, 0.6, np.pi, 0, 0])]
    for _ in range(n - 1):
        d = rng.uniform(-0.3, 0.3, 6)
        d[:3] *= 0.3
        flange.append(flange[0] @ posture_to_matrix(d))
    return flange


@pytest.mark.parametrize("mount", ["wrist", "static"])
def test_solve_recovers_mount(mount):
    flange = _views()
    if mount == "wrist":
        board_in_base = flange[0] @ X @ posture_to_matrix([0, 0, 0.5, 0, 0, 0])
        cam_board = [np.linalg.inv(f @ X) @ board_in_base for f in flange]
    else:  # X = base -> camera; board fixed on the flange
        board_on_flange = posture_to_matrix([0, 0, 0.05, 0, 0, 0])
        cam_board = [np.linalg.inv(X) @ f @ board_on_flange for f in flange]
    result = cal.solve_hand_eye(flange, cam_board, mount)
    mm, deg = cal.compare(X, result["extrinsics"])
    assert mm < 0.1 and deg < 0.01 and result["spread_mm"] < 0.1


def test_solve_needs_views():
    with pytest.raises(ValueError, match=">= 3"):
        cal.solve_hand_eye([np.eye(4)] * 2, [np.eye(4)] * 2)


def test_pivot_views_look_at_the_same_point():
    start = [0.5, 0.1, 0.6, np.pi, 0, 0]
    views = cal.pivot_views(start, 0.5)
    pivots = [(posture_to_matrix(v) @ [0, 0, 0.5, 1])[:3] for v in views[:13]]
    assert np.allclose(pivots, pivots[0], atol=1e-9) and len(views) == 17


def test_use_hand_eye_feeds_camera_to_base():
    frame = {"camera_mount": "wrist", "flange_posture": [0.5, 0, 0.6, np.pi, 0, 0]}
    result = {"mount": "wrist", "extrinsics": X.tolist()}
    p = camera_to_base([0, 0, 0.5], cal.use_hand_eye(frame, result))
    expected = posture_to_matrix(frame["flange_posture"]) @ X @ [0, 0, 0.5, 1]
    assert np.allclose(p, expected[:3])
    with pytest.raises(ValueError, match="static"):
        cal.use_hand_eye({**frame, "camera_mount": "static"}, result)


def test_capture_in_sim_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "OUT", tmp_path)
    out = tmp_path / "hand_eye.json"
    assert calibrate.main(["--out", str(out), "capture", "--sim"]) == 0
    result = cal.load(out)
    assert result["views"] == 17 and result["spread_mm"] < calibrate.GOOD_MM
    run = next(p for p in tmp_path.iterdir() if p.is_dir())
    assert calibrate.main(["--out", str(out), "solve", str(run)]) == 0
    assert calibrate.main(["board"]) == 0 and (tmp_path / "board.png").exists()
