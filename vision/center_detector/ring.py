"""The lock's 14.5 mm key-cylinder ring, from a colour crop around the centre detector's point.

    model = ring.load()                      # ring_model.pt next to this file
    r = ring.locate(model, bgr, (u, v), fx)  # (u, v) from predict.locate; fx from the intrinsics
    r.center, r.axes, r.angle, r.distance_m

Colour only. The distance is fx * 14.5 mm / ring diameter (px): no depth needed, so it still
works closer than the D455's minimum range. Held out (32 D405 frames, one session): centre 2.3 px,
distance about 6 % (90 % within 17 %); on harder unseen frames about 11 %. Use it to confirm the
distance, not to drive into contact. Trained on rings of about 12-90 px across.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
SCALE = np.array([2, 2, 40, 40, 40], np.float32)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Ring:
    center: tuple[float, float]  # px, full image
    axes: tuple[float, float]  # semi-axes, px, major first
    angle: float  # deg
    distance_m: float | None = None  # camera -> ring, from its size


def load(model_file: Path | str = HERE / "ring_model.pt"):
    ck = torch.load(model_file, map_location="cpu")
    if ck.get("features", "rgb") != "rgb":
        raise ValueError("this loader takes the colour-only ring model")
    net = torchvision.models.resnet18()
    net.fc = torch.nn.Linear(512, 5)
    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    return ck["S"], ck["ring_mm"], net.eval()


def decode(p, s: int):
    """Network output -> (cx, cy, a, b, angle) in crop px, a >= b."""
    p = np.asarray(p, float) / SCALE
    m = np.array([[p[2], p[3]], [p[3], p[4]]]) * s * s
    w, v = np.linalg.eigh(m)
    w = np.maximum(w, 1e-6)
    angle = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])))
    return (p[0] + 0.5) * s, (p[1] + 0.5) * s, float(np.sqrt(w[1])), float(np.sqrt(w[0])), angle


@torch.no_grad()
def locate(model, bgr: np.ndarray, center_px, fx: float | None = None) -> Ring:
    s, ring_mm, net = model
    u, v = map(float, center_px)
    crop = cv2.getRectSubPix(bgr, (s, s), (u, v))
    x = torch.from_numpy(crop[None]).permute(0, 3, 1, 2).float() / 255
    x = (x[:, [2, 1, 0]] - MEAN) / STD
    cx, cy, a, b, ang = decode(net(x)[0].numpy(), s)
    center = (u - s / 2 + cx, v - s / 2 + cy)
    dist = fx * ring_mm / 1000 / (2 * a) if fx else None
    return Ring(center, (a, b), ang, dist)
