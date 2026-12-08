"""
Perception: find what the task needs in a camera frame.

Supports a trained Ultralytics YOLO detector (classes: ``door_knob``, ``m6_bolt``)
stored at ``data/models/best.pt``, with a nearest-depth fallback when no weights are
present yet. Keep the interface: frame in, list of ``Detection`` out.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from team_solution.geometry import backproject, camera_to_base, depth_at

DEFAULT_WEIGHTS = Path("data/models/best.pt")
YOLO_CLASSES = ("Bolt", "Knob")


@dataclass
class Detection:
    label: str
    u: int  # pixel column in the colour image
    v: int  # pixel row
    score: float
    point_cam: np.ndarray | None = None  # m, colour camera frame
    point_base: np.ndarray | None = None  # m, robot base frame
    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2) in pixels


@lru_cache(maxsize=2)
def _load_yolo_model(weights_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            'ultralytics is required for YOLO inference. Run: pip install -e ".[vision]"'
        ) from exc
    return YOLO(weights_path)


def detect_yolo(
    frame: dict,
    weights: str | Path = DEFAULT_WEIGHTS,
    conf: float = 0.25,
    imgsz: int = 640,
    model: Any | None = None,
) -> list[Detection]:
    """
    Run YOLO detection / segmentation on ``frame["color"]`` (RGB uint8) and return
    ``Detection`` objects with centre ``(u, v)`` (mask centroid when segmentation masks
    are available, otherwise box centre) and pixel bounding box ``(x1, y1, x2, y2)``.
    """
    if model is None:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {weights_path}. Train with: "
                "python scripts/train_yolo.py train"
            )
        model = _load_yolo_model(str(weights_path))

    # Pass a PIL Image so RGB channel order from RealSense is preserved (OpenCV uses BGR)
    image = Image.fromarray(np.asarray(frame["color"], dtype=np.uint8))
    results = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)

    detections: list[Detection] = []
    for res in results:
        names = getattr(res, "names", None) or dict(enumerate(YOLO_CLASSES))
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = np.asarray(boxes.xyxy.cpu() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy)
        confs = np.asarray(boxes.conf.cpu() if hasattr(boxes.conf, "cpu") else boxes.conf)
        clss = np.asarray(boxes.cls.cpu() if hasattr(boxes.cls, "cpu") else boxes.cls)
        masks = getattr(res, "masks", None)
        mask_polys = getattr(masks, "xy", None) if masks is not None else None
        for idx, (box, score, cls_id) in enumerate(zip(xyxy, confs, clss, strict=True)):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            if mask_polys is not None and idx < len(mask_polys) and len(mask_polys[idx]) > 0:
                poly = np.asarray(mask_polys[idx], dtype=float)
                u, v = int(round(poly[:, 0].mean())), int(round(poly[:, 1].mean()))
            else:
                u, v = (x1 + x2) // 2, (y1 + y2) // 2
            label = str(names.get(int(cls_id), f"class_{int(cls_id)}"))
            detections.append(
                Detection(label=label, u=u, v=v, score=float(score), bbox=(x1, y1, x2, y2))
            )
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections


def _detect_nearest_depth(frame: dict) -> list[Detection]:
    """Fallback detector: centre of the nearest depth cluster within 2 cm."""
    depth = frame["depth"]
    valid = depth > 0
    if not valid.any():
        return []
    closest = depth[valid].min()
    near = valid & (depth <= closest + 0.02 / frame["depth_scale"])
    vs, us = np.nonzero(near)
    return [Detection("nearest", int(us.mean()), int(vs.mean()), 1.0)]


def detect(
    frame: dict,
    weights: str | Path | None = None,
    conf: float = 0.25,
) -> list[Detection]:
    """
    Detect task objects in ``frame`` (what ``hw.rgbd()`` returns).

    Uses YOLO automatically when ``weights`` is passed or ``data/models/best.pt`` exists;
    otherwise falls back to the nearest-depth baseline.
    """
    target_weights = DEFAULT_WEIGHTS if weights is None else Path(weights)
    if target_weights.exists():
        return detect_yolo(frame, weights=target_weights, conf=conf)
    if weights is not None:
        raise FileNotFoundError(f"YOLO weights not found at {target_weights}")
    return _detect_nearest_depth(frame)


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
