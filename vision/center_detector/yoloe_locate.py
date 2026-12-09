"""Handle locator with YOLOE (open-vocabulary detector), no training: example boxes only.

    python vision/center_detector/yoloe_locate.py FRAME_color.png [...]

yoloe_prompts.pt holds the visual-prompt embeddings of example boxes drawn on phone photos (a
front and a side view of the key cylinder), so no reference images are needed at run time.
Needs `pip install ultralytics` in the detector's venv; the YOLOE weights (yoloe-26l-seg.pt,
79 MB) download on first use. Handle only: its nut examples also match the key cylinder and
bright metal in the bottle hole, so the nut comes from predict.py.
"""

import argparse
from pathlib import Path

import cv2
import torch

HERE = Path(__file__).resolve().parent
MIN_CONF = 0.1  # 9 Dec: on D405 frames 36 answers at >= 0.1, all correct; D455 frames: max 0.04


def load(weights: str = "yoloe-26l-seg.pt"):
    from ultralytics import YOLOE

    p = torch.load(HERE / "yoloe_prompts.pt")
    model = YOLOE(weights)
    model.set_classes(p["names"], p["vpe"])
    return model, p["target"]


def locate_handle(model, bgr, min_conf: float = MIN_CONF):
    """(pixel, confidence) of the key cylinder's centre, or None if not found."""
    yolo, targets = model
    r = yolo.predict(bgr, conf=min_conf, verbose=False, agnostic_nms=False)[0]
    best = None
    for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if targets[int(k)] == "handle_center" and (best is None or c > best[1]):
            best = (((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+", type=Path)
    a = ap.parse_args()
    model = load()
    for f in a.frames:
        hit = locate_handle(model, cv2.imread(str(f)))
        print(
            f.name,
            "not found"
            if hit is None
            else f"px=({hit[0][0]:.0f},{hit[0][1]:.0f}) conf={hit[1]:.2f}",
        )


if __name__ == "__main__":
    main()
