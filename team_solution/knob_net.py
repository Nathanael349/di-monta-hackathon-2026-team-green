"""
The knob's key cylinder in a colour image by Rahul's centre detector (``feat/center-detector``:
``vision/center_detector``, the 11.12. model, ResNet-18 heatmaps, plain RGB), run with OpenCV's
DNN module from an ONNX export (``models/knob_centre.onnx``, fp16 weights): no PyTorch on the
robot's PC or in the ROS image.

``locate(color)`` gives the centre of the key cylinder's face (the label's definition: on a side
view the centre of its end face, not its axis) and the heatmap's peak (0..1, the confidence).
Below ``MIN_PEAK``, or where the nut's output is as strong at the same spot, it is "not found"
(``None``): the arm must not act on it.

On the robot's own D455 frames of 10.12. (``tests/data/knob_real``) it lands 1 px (far look) and
2.5 px (near look) from the disc OpenCV's circle detector found there, peaks 0.91 and 0.78.

The export (once, in a venv with torch, torchvision, onnx, onnxconverter-common)::

    t, net = predict.load("center_detector.pt")         # vision/center_detector/predict.py
    torch.onnx.export(net, torch.zeros(1, 5, 360, 640), "knob_centre32.onnx", opset_version=11,
                      input_names=["x"], output_names=["heat"], dynamo=False)
    onnx.save(float16.convert_float_to_float16(onnx.load("knob_centre32.onnx"),
                                               keep_io_types=True), "knob_centre.onnx")
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("models") / "knob_centre.onnx"
W, H, STRIDE = 640, 360, 4  # the network's input (letterboxed) and its heatmap's cell, px
TARGETS = ("handle_center", "nut_center")
MIN_PEAK = 0.35  # the handle's (vision/center_detector/predict.py): no wrong answer held out
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PAD = 96  # the letterbox's grey


@dataclass
class Hit:
    u: float  # px, in the image given
    v: float
    peak: float  # the heatmap's height there, 0..1


@lru_cache(maxsize=1)
def _net(path: str = str(MODEL)):
    import cv2

    if not Path(path).exists():
        raise FileNotFoundError(f"no {path}: the knob detector's model (git pull)")
    return cv2.dnn.readNetFromONNX(path)


def _input(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """The network's input (1, 5, H, W): the image letterboxed, ImageNet-normalised, and the
    two filter channels the model was trained without (zeros); with the scale and offsets."""
    import cv2

    h, w = rgb.shape[:2]
    scale = min(W / w, H / h)
    nw, nh = round(w * scale), round(h * scale)
    canvas = np.full((H, W, 3), PAD, np.uint8)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(rgb[..., :3], (nw, nh),
                                                    interpolation=cv2.INTER_AREA)  # fmt: skip
    f = (canvas.astype(np.float32) / 255 - MEAN) / STD
    x = np.concatenate([f, np.zeros((H, W, 2), np.float32)], 2).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x), scale, ox, oy


def heatmaps(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """The network's two heatmaps (2, H/4, W/4) for an RGB image, and the letterbox."""
    x, scale, ox, oy = _input(rgb)
    net = _net()
    net.setInput(x)
    return net.forward()[0], scale, ox, oy


def peak(hm: np.ndarray) -> tuple[float, float, float]:
    """The heatmap's peak to a fraction of a cell: a parabola through the log of the cells either
    side (exact for the Gaussian it was trained on). ``(x, y)`` in cells, and its height."""
    iy, ix = np.unravel_index(int(hm.argmax()), hm.shape)
    xy = [float(ix), float(iy)]
    for d, (i, n) in enumerate(((ix, hm.shape[1]), (iy, hm.shape[0]))):
        if 0 < i < n - 1:
            at = (lambda j: hm[iy, j]) if d == 0 else (lambda j: hm[j, ix])
            a, b, c = (np.log(max(float(at(j)), 1e-6)) for j in (i - 1, i, i + 1))
            if a - 2 * b + c < 0:
                xy[d] += float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5))
    return xy[0], xy[1], float(hm[iy, ix])


def locate(rgb: np.ndarray, min_peak: float = MIN_PEAK, near=None,
           radius: float | None = None) -> Hit | None:  # fmt: skip
    """The key cylinder's centre in an RGB image, or ``None`` (not found: below ``min_peak``,
    or the nut's output as strong there). ``near`` (u, v) and ``radius`` (px): only a peak
    within that of ``near`` counts (the heatmap outside is ignored)."""
    heat, scale, ox, oy = heatmaps(rgb)
    hm = heat[0].copy()
    if near is not None and radius is not None:
        yy, xx = np.mgrid[: hm.shape[0], : hm.shape[1]]
        cu, cv_ = (near[0] * scale + ox) / STRIDE, (near[1] * scale + oy) / STRIDE
        hm[np.hypot(xx - cu, yy - cv_) > radius * scale / STRIDE] = 0.0
    fx, fy, height = peak(hm)
    iy, ix = int(round(fy)), int(round(fx))
    iy, ix = min(max(iy, 0), hm.shape[0] - 1), min(max(ix, 0), hm.shape[1] - 1)
    if height < min_peak or float(heat[1, iy, ix]) >= height:
        return None
    return Hit((fx * STRIDE - ox) / scale, (fy * STRIDE - oy) / scale, height)
