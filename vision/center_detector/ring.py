"""The lock's 14.5 mm key-cylinder ring, from a colour crop around the centre detector's point.

    model = ring.load()                      # ring_model.pt next to this file
    r = ring.locate(model, bgr, (u, v), fx)  # (u, v) from predict.locate; fx from the intrinsics
    r.center, r.axes, r.angle, r.distance_m

Colour only. The distance is fx * 14.5 mm / ring diameter (px): no depth needed, so it still
works closer than the D455's minimum range. The network's ring is refined by the cylinder's
edge where OpenCV finds one close to it (``Ring.source``). Held out (32 D405 frames, one
session): centre 2.3 px, distance about 6 % (90 % within 17 %); on harder unseen frames about
11 %. Use it to confirm the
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
REACH = 24.0  # px: the ring was trained on crops up to this far off its centre
SCALE = np.array([2, 2, 40, 40, 40], np.float32)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Ring:
    center: tuple[float, float]  # px, full image
    axes: tuple[float, float]  # semi-axes, px, major first
    angle: float  # deg
    distance_m: float | None = None  # camera -> ring, from its size
    # "edge": the network's ring, refined by the cylinder's edge (OpenCV); "net": no clear edge;
    # "disagree": an edge, but not where the network has it: don't trust either
    source: str = "net"


class Mean(torch.nn.Module):
    """Several networks trained alike (seeds), their outputs averaged: one network's answer
    swings a few % with its seed."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x) for n in self.nets]).mean(0)


def load(model_file: Path | str = HERE / "ring_model.pt"):
    ck = torch.load(model_file, map_location="cpu")
    if ck.get("features", "rgb") != "rgb":
        raise ValueError("this loader takes the colour-only ring model")
    nets = []
    for sd in ck.get("state_dicts", [ck.get("state_dict")]):
        net = torchvision.models.resnet18()
        net.fc = torch.nn.Linear(512, 5)
        net.load_state_dict({k: v.float() for k, v in sd.items()})
        nets.append(net)
    return ck["S"], ck["ring_mm"], (nets[0] if len(nets) == 1 else Mean(nets)).eval()


def decode(p, s: int):
    """Network output -> (cx, cy, a, b, angle) in crop px, a >= b."""
    p = np.asarray(p, float) / SCALE
    m = np.array([[p[2], p[3]], [p[3], p[4]]]) * s * s
    w, v = np.linalg.eigh(m)
    w = np.maximum(w, 1e-6)
    angle = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])))
    return (p[0] + 0.5) * s, (p[1] + 0.5) * s, float(np.sqrt(w[1])), float(np.sqrt(w[0])), angle


# the edge fit must land this close to the network's ring to replace it: centre (x its radius)
# and size. On 11.12. D455 frames the network read 2-9 % large, the edge 1-3 % of the truth
EDGE_CENTER, EDGE_SIZE = 0.15, 0.10


def edge_fit(bgr: np.ndarray, center, a: float, contrast: float = 25.0):
    """The key cylinder's outline near ``center`` (radius about ``a`` px): the silver disc's
    pixels, brighter than half-way to the dark ring round it (and ``contrast`` brighter on
    average: 25 found it on 66 of 138 D405 frames, size vs depth +0.7 % median; 40 on 35), an
    ellipse fitted to them (as
    ``team_solution.knob.find_disc``). ``(cx, cy, a, b, angle)`` or ``None``."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = int(np.ceil(1.8 * a))
    u, v = int(round(center[0])), int(round(center[1]))
    x0, y0 = max(0, u - k), max(0, v - k)
    patch = gray[y0 : v + k + 1, x0 : u + k + 1]
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    dist = np.hypot(xx + x0 - center[0], yy + y0 - center[1])
    inside, around = patch[dist < 0.6 * a], patch[(dist > 1.3 * a) & (dist < 1.8 * a)]
    if inside.size == 0 or around.size == 0 or inside.mean() < around.mean() + contrast:
        return None  # not a bright disc on something darker
    mask = (patch > (inside.mean() + around.mean()) / 2).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = (float(center[0] - x0), float(center[1] - y0))
    near = [q for q in contours if len(q) >= 6 and cv2.pointPolygonTest(q, c, False) >= 0]
    if not near:
        return None
    (eu, ev), (w, h), ang = cv2.fitEllipse(max(near, key=cv2.contourArea))
    big, small = max(w, h) / 2, min(w, h) / 2
    if small / big < 0.6:
        return None
    return eu + x0, ev + y0, big, small, ang if w >= h else ang + 90


@torch.no_grad()
def locate(model, bgr: np.ndarray, center_px, fx: float | None = None) -> Ring:
    s, ring_mm, net = model
    u, v = map(float, center_px)
    crop = cv2.getRectSubPix(bgr, (s, s), (u, v))
    x = torch.from_numpy(crop[None]).permute(0, 3, 1, 2).float() / 255
    x = (x[:, [2, 1, 0]] - MEAN) / STD
    cx, cy, a, b, ang = decode(net(x)[0].numpy(), s)
    center, source = (u - s / 2 + cx, v - s / 2 + cy), "net"
    e = edge_fit(bgr, center, a)
    if e is not None:
        close = np.hypot(e[0] - center[0], e[1] - center[1]) < EDGE_CENTER * a
        if close and abs(e[2] / a - 1) < EDGE_SIZE:
            (center, (a, b), ang), source = (e[:2], e[2:4], e[4]), "edge"
        else:
            source = "disagree"
    dist = fx * ring_mm / 1000 / (2 * a) if fx else None
    return Ring(center, (a, b), ang, dist, source)
