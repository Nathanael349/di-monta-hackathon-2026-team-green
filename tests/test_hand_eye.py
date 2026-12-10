import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hand_eye as he  # noqa: E402

from team_solution.geometry import posture_to_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_recovers_a_known_mount():
    rng = np.random.default_rng(0)
    x = posture_to_matrix([-0.076, 0.012, 0.012, 0.15, -0.01, 1.57])  # flange <- camera
    board = posture_to_matrix([0.3, -0.9, 0.0, 0.0, 0.0, 0.4])  # base <- board, fixed
    flange, cam_board = [], []
    for _ in range(15):
        tilt = rng.uniform(-0.5, 0.5, 3)
        f = posture_to_matrix([0.3, -0.9, 0.6, np.pi + tilt[0], tilt[1], tilt[2]])
        flange.append(f)
        cam_board.append(np.linalg.inv(f @ x) @ board)
    res = he.solve(flange, cam_board)["daniilidis"]
    assert np.allclose(res["x"], x, atol=1e-6)
    assert res["spread_mm"] < 1e-3


@pytest.mark.skipif(not (ROOT / "data/calib/20261208_115322").exists(), reason="no 8 Dec frames")
def test_reproduces_the_8_dec_calibration(tmp_path):
    import subprocess

    out = tmp_path / "he.json"
    calib = sorted((ROOT / "data/calib").glob("20261208_*"))
    script = ROOT / "scripts/hand_eye.py"
    subprocess.run([sys.executable, str(script), *map(str, calib), "-o", str(out)], check=True)
    import json

    new = np.array(json.loads(out.read_text())["extrinsics"])
    old = np.array(json.loads((ROOT / "data/hand_eye.json").read_text())["extrinsics"])
    assert np.linalg.norm(new[:3, 3] - old[:3, 3]) < 1e-3  # within 1 mm
