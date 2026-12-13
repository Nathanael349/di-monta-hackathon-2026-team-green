"""Centre detector: heatmap peak back to the input image, the confidence gate, deprojection."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the detector's own venv; the team venv has no torch
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/center_detector"))
import predict  # noqa: E402
import train_center_detector as t  # noqa: E402


def fake_model(cell_xy, height):
    """A 'network' whose handle heatmap has one peak in output cell cell_xy."""

    def net(_x):
        heat = torch.zeros(1, 2, t.H // t.STRIDE, t.W // t.STRIDE)
        heat[0, 0, cell_xy[1], cell_xy[0]] = height
        return heat

    return t, net


def test_peak_maps_back_to_the_input_image():
    # a 1280x720 frame fills the 640x360 canvas exactly: scale 0.5, no padding
    hits = predict.locate(fake_model((40, 30), 0.9), np.zeros((720, 1280, 3), np.uint8))
    assert hits["handle_center"].pixel == (40 * t.STRIDE / 0.5, 30 * t.STRIDE / 0.5)
    assert hits["nut_center"] is None  # its heatmap is flat: not found


def test_peak_between_cells_is_found_to_a_fraction_of_a_cell():
    yy, xx = np.mgrid[:90, :160]
    hm = np.exp(-((xx - 40.3) ** 2 + (yy - 29.6) ** 2) / (2 * 1.5**2))  # the training target
    x, y, _ = t.peak(hm)
    assert abs(x - 40.3) < 0.05 and abs(y - 29.6) < 0.05


def test_stage_keeps_the_lock_when_the_nut_output_also_fires_there():
    def net(_x):  # dim light: both outputs peak on the lock, the nut one higher
        heat = torch.zeros(1, 2, t.H // t.STRIDE, t.W // t.STRIDE)
        heat[0, 0, 30, 40], heat[0, 1, 30, 40] = 0.6, 0.7
        return heat

    frame = np.zeros((720, 1280, 3), np.uint8)
    assert predict.locate((t, net), frame)["handle_center"] is None
    hits = predict.locate((t, net), frame, only="handle_center")
    assert hits["handle_center"] is not None and hits["nut_center"] is None


def test_low_peak_is_not_found():
    hits = predict.locate(fake_model((40, 30), 0.1), np.zeros((720, 1280, 3), np.uint8))
    assert hits["handle_center"] is None


def test_depth_gives_camera_point():
    k = {"fx": 640.0, "fy": 640.0, "cx": 640.0, "cy": 360.0}
    meta = {"intrinsics": k, "depth_scale": 0.001}
    depth = np.full((720, 1280), 800, np.uint16)  # 0.8 m everywhere
    hit = predict.locate(fake_model((80, 45), 0.9), np.zeros((720, 1280, 3), np.uint8), depth, meta)
    u, _ = hit["handle_center"].pixel
    assert hit["handle_center"].point_cam == pytest.approx([(u - 640) * 0.8 / 640, 0.0, 0.8])
    assert hit["handle_center"].point_base is None  # no wrist pose in this meta


MODEL = Path(__file__).resolve().parents[1] / "vision/center_detector/center_detector.pt"
FRAMES = Path(__file__).resolve().parents[1] / "data/vision_metal_v1/captures"


@pytest.mark.skipif(not FRAMES.exists(), reason="needs the D405 captures in data/ (team drive)")
def test_shipped_model_finds_each_part_and_only_that_part():
    """Smoke test of the committed model on two frames it was trained on: catches a broken or
    swapped model file, not a measure of accuracy (that is the held-out table in the README)."""
    import cv2

    model = predict.load(MODEL)
    handle = cv2.imread(str(FRAMES / "handle_day1/20261209T155549_665262Z_043_color.png"))
    nut = cv2.imread(str(FRAMES / "nut_day1/20261209T160229_734762Z_030_color.png"))
    on_handle, on_nut = predict.locate(model, handle), predict.locate(model, nut)
    assert on_handle["handle_center"] is not None and on_handle["nut_center"] is None
    assert on_nut["nut_center"] is not None and on_nut["handle_center"] is None
    x, y = on_handle["handle_center"].pixel
    assert abs(x - 499) < 20 and abs(y - 322) < 20  # the labelled key cylinder (line 25)


@pytest.mark.skipif(not FRAMES.exists(), reason="needs the D405 captures in data/ (team drive)")
def test_lock_is_never_reported_on_the_nut_or_the_reverse():
    """Even with no confidence threshold, neither output may claim the other part's spot."""
    import cv2

    model = predict.load(MODEL)
    for frame, own, other in (
        ("handle_day1/20261209T155549_665262Z_043_color.png", "handle_center", "nut_center"),
        ("nut_day1/20261209T160229_734762Z_030_color.png", "nut_center", "handle_center"),
    ):
        bgr = cv2.imread(str(FRAMES / frame))
        part = predict.locate(model, bgr)[own].pixel
        wrong = predict.locate(model, bgr, min_peak=0.0)[other]
        assert wrong is None or np.hypot(*np.subtract(wrong.pixel, part)) > 50


@pytest.mark.skipif(not FRAMES.exists(), reason="needs the D405 captures in data/ (team drive)")
def test_live_check_on_a_cell_style_frame(tmp_path):
    """live_check end to end on a frame shaped like hw.rgbd(): lock found, ring sized sensibly."""
    import json

    import cv2
    import ring

    import live_check

    base = FRAMES / "handle_day1/20261209T155549_665262Z_043"
    m = json.loads(Path(f"{base}_meta.json").read_text())
    ci = m["color"]["intrinsics"]
    frame = {
        "color": cv2.cvtColor(cv2.imread(f"{base}_color.png"), cv2.COLOR_BGR2RGB),
        "depth": cv2.imread(f"{base}_depth.png", cv2.IMREAD_UNCHANGED),
        "depth_scale": m["depth"]["depth_scale_m_per_unit"],
        "intrinsics": {
            "fx": ci["fx"],
            "fy": ci["fy"],
            "cx": ci["ppx"],
            "cy": ci["ppy"],
            "width": ci["width"],
            "height": ci["height"],
            "distortion": ci["coeffs"],
        },
        "camera_mount": "wrist",
        "extrinsics": None,
        "flange_posture": [0] * 6,
    }

    class FakeHw:
        def rgbd(self):
            return frame

    rep = live_check.check(FakeHw(), predict.load(MODEL), ring.load(), tmp_path)
    h = rep["handle_center"]
    assert abs(h["pixel"][0] - 499) < 20 and abs(h["pixel"][1] - 322) < 20
    assert h["pixel"] == h["ring_px"][:2] and "ring_far" not in h  # the ring's centre is the lock
    assert rep["nut_center"] == "not found"
    assert 0.5 * h["depth_m"] < h["ring_distance_m"] < 1.5 * h["depth_m"]
    assert len(list(tmp_path.glob("*_overlay.jpg"))) == 1

    frame["depth"] = np.zeros_like(frame["depth"])  # D455 too close: no depth at all
    h = live_check.check(FakeHw(), predict.load(MODEL), ring.load(), tmp_path)["handle_center"]
    assert h["depth_from"] == "ring" and h["depth_m"] == h["ring_distance_m"]

    frame["depth"] = np.full_like(frame["depth"], round(2.5 / frame["depth_scale"]))
    rep = live_check.check(FakeHw(), predict.load(MODEL), ring.load(), tmp_path)
    assert rep["handle_center"].startswith("not found")  # a lock-sized ring 2.5 m away: not it
