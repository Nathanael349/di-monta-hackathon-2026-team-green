"""side_plane on a made-up view: a tilted face, a knob proud of it, an 80 mm ArUco above it."""

import json

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from team_solution import side_plane as sp

K = {"width": 640, "height": 480, "fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0,
     "distortion": [0.0] * 5}  # fmt: skip
# the camera looks along the base's +x, image down = base -z
R_BC = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
CAM = np.array([-0.9, -1.3, 0.6])
YAW = np.radians(20)  # the face turned about z, seen slanted
N = np.array([-np.cos(YAW), -np.sin(YAW), 0.0])  # the face's normal, towards the camera
C = np.array([-0.43, -1.32, 0.55])  # a point on the face: the knob's foot
UP = np.array([0.0, 0.0, 1.0])
SIDE = np.cross(UP, N)
KNOB_OUT, KNOB_W, KNOB_H = 0.03, 0.025, 0.09
MARKER_SIDE, MARKER_UP = 0.08, 0.10  # the marker's centre this far above the knob's foot


def _frame(seed: int, marker: bool = True, decoy=None) -> dict:
    """``decoy``: ``(side, up, width, height, out)`` (m) of a second thing proud of the face."""
    h, w = K["height"], K["width"]
    v, u = np.indices((h, w), dtype=float)
    rays = np.dstack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)]) @ R_BC.T
    t = ((C - CAM) @ N) / (rays @ N)  # on the face
    t_k = ((C + N * KNOB_OUT - CAM) @ N) / (rays @ N)  # on the knob's front face
    hit = CAM + rays * t_k[..., None]
    a, b = (hit - C) @ SIDE, (hit - C) @ UP
    knob = (np.abs(a) < KNOB_W / 2) & (np.abs(b) < KNOB_H / 2)
    t = np.where(knob, t_k, t)
    if decoy is not None:
        ds, du, dw, dh, dout = decoy
        t_d = ((C + N * dout - CAM) @ N) / (rays @ N)
        hit = CAM + rays * t_d[..., None]
        a, b = (hit - C) @ SIDE - ds, (hit - C) @ UP - du
        t = np.where((np.abs(a) < dw / 2) & (np.abs(b) < dh / 2), np.minimum(t, t_d), t)
    z = t * (rays @ R_BC[:, 2])  # along the camera's axis
    z += np.random.default_rng(seed).normal(0, 0.0015, z.shape)
    color = np.full((h, w, 3), 90, np.uint8)
    # the marker, drawn where its corners project (OpenCV's order: TL, TR, BR, BL)
    m = sp.MARKER
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker  # < 4.7
    img = draw(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m["dict"])), m["id"], 300)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    s = MARKER_SIDE / 2 * 420 / 300  # the white border too
    mc = C + UP * MARKER_UP
    corners3 = [mc - SIDE * s + UP * s, mc + SIDE * s + UP * s, mc + SIDE * s - UP * s,
                mc - SIDE * s - UP * s]  # fmt: skip
    px = []
    for p in corners3:
        q = R_BC.T @ (p - CAM)
        px.append([K["fx"] * q[0] / q[2] + K["cx"], K["fy"] * q[1] / q[2] + K["cy"]])
    hmat = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [419, 0], [419, 419], [0, 419]]), np.float32(px)
    )
    warped = cv2.warpPerspective(img, hmat, (w, h), borderValue=0)
    mask = cv2.warpPerspective(np.full_like(img, 255), hmat, (w, h)) > 0
    for ch in range(3):
        if marker:
            color[..., ch][mask] = warped[mask]
    return {
        "color": color, "depth": np.round(z * 1000).astype(np.uint16), "depth_scale": 0.001,
        "intrinsics": K, "camera_mount": "wrist", "extrinsics": np.eye(4).tolist(),
        "flange_posture": list(CAM) + list(Rotation.from_matrix(R_BC).as_rotvec()),
        "joints": [0.0] * 6,
    }  # fmt: skip


def test_plane_knob_and_marker():
    v = sp.fit_view([_frame(s) for s in range(3)], name="synthetic")
    assert np.degrees(np.arccos(v["n"] @ N)) < 0.5
    assert abs(v["d"] - N @ C) < 0.002
    kb = v["knob"]
    assert kb is not None and np.linalg.norm(kb["foot"] - C) < 0.008
    assert abs(kb["out"] - KNOB_OUT) < 0.006
    assert kb["bar_deg_from_up"] < 10  # the bar stands upright
    mk = v["marker"]
    assert mk is not None and mk["normal_deg"] < 3
    assert abs(mk["side_implied"] - MARKER_SIDE) < 0.004
    assert np.linalg.norm(mk["centre"] - (C + UP * MARKER_UP)) < 0.006


def test_fit_folder_writes_results(tmp_path):
    from team_solution.locate import record

    for name in ("a", "b"):
        record([_frame(s) for s in range(2)], tmp_path / name, name)
    res, views = sp.fit_folder(tmp_path, ["a", "b"])
    data = json.loads((tmp_path / "side_plane.json").read_text())
    assert np.allclose(data["result"]["normal"], N, atol=0.01)
    assert data["result"]["knob"]["views"] == 2
    clouds = json.loads((tmp_path / "side_plane_clouds.json").read_text())["clouds"]
    assert set(clouds) == {"a", "b"}
    assert (tmp_path / "side_plane.png").exists()


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(1)
    on = rng.uniform(-0.2, 0.2, (2000, 2))
    pts = np.column_stack([on, 0.001 * rng.normal(size=2000)])
    pts = np.vstack([pts, rng.uniform(-0.2, 0.2, (800, 3))])
    n, c, inl, rms = sp.ransac_plane(pts)
    assert abs(abs(n[2]) - 1) < 1e-3 and rms < 0.002 and inl[:2000].mean() > 0.95


def test_no_face_is_an_error():
    f = _frame(0)
    f["depth"] = np.zeros_like(f["depth"])
    with pytest.raises(ValueError):
        sp.fit_view([f])


def test_no_marker_the_prior_and_the_gate():
    """No marker: the search round a prior 9 cm too high (as ICP's slides); a 15 x 15 cm thing
    proud of the face nearer the prior than the knob is rejected by its size, the knob found."""
    decoy = (0.0, 0.14, 0.15, 0.15, 0.03)  # 2 cm above the knob's top
    frames = [_frame(s, marker=False, decoy=decoy) for s in range(3)]
    prior = {"foot": C + UP * 0.09 + N * 0.002, "n": N, "up": UP}
    v = sp.fit_view(frames, sp.MARKER, "no marker", prior)
    assert v["marker"] is None and v["search"]["by"] == "icp"
    assert np.degrees(np.arccos(v["n"] @ N)) < 0.5
    assert np.linalg.norm(v["knob"]["foot"] - C) < 0.008
    bad = [c for c in v["candidates"] if not c["ok"]]
    assert any(np.linalg.norm(c["foot"] - (C + UP * 0.14)) < 0.06 for c in bad)
    assert all("across" in " ".join(c["why"]) or "long" in " ".join(c["why"]) for c in bad
               if c["px"] >= sp.KNOB_GATE["px"])  # fmt: skip


def test_no_knob_no_guess():
    """Only something knob-unlike in the box: no knob, rather than the wrong one."""
    frames = [_frame(s, marker=False, decoy=(0.0, 0.0, 0.15, 0.15, 0.05)) for s in range(2)]
    prior = {"foot": C, "n": N, "up": UP}
    v = sp.fit_view(frames, None, "no knob", prior)
    assert v["knob"] is None and v["candidates"] and not any(c["ok"] for c in v["candidates"])


def test_gate():
    knobby = {"px": 1500, "out": 0.03, "across": 0.03, "long": 0.10}
    assert sp.gate(knobby) == []
    assert sp.gate(dict(knobby, across=0.15, long=0.15))  # a hand
    assert sp.gate(dict(knobby, out=0.01))  # a label
    assert sp.gate(dict(knobby, px=40))  # noise
