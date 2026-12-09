"""
Live camera viewer for testing the trained YOLO model on the robot's RealSense D455
(without moving the robot at all).

Draws bounding boxes, segmentation masks, class labels, confidence scores, and
(when depth is available) distance in metres.

Usage:
    # Against the hardware server on the robot PC:
    .venv/bin/python scripts/live_yolo_viewer.py

    # Against a remote hardware server or lower confidence threshold:
    .venv/bin/python scripts/live_yolo_viewer.py --url http://<hardware-pc>:8080 --conf 0.2

    # Test offline against recorded frames or your laptop webcam:
    .venv/bin/python scripts/live_yolo_viewer.py --replay data/recordings
    .venv/bin/python scripts/live_yolo_viewer.py --webcam

Controls:
    q / ESC : quit
    s       : save current annotated frame to data/predictions/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from team_solution.geometry import depth_at
from team_solution.hw_client import HardwareClient


def _annotate(
    model,
    color_rgb: np.ndarray,
    depth=None,
    depth_scale=None,
    conf: float = 0.25,
    imgsz: int = 640,
) -> tuple[np.ndarray, int]:
    """Run YOLO prediction on RGB image and return BGR annotated frame + count."""
    results = model.predict(Image.fromarray(color_rgb), conf=conf, imgsz=imgsz, verbose=False)
    res = results[0]
    # res.plot() returns a BGR uint8 image ready for cv2.imshow
    vis = res.plot()

    if depth is not None and depth_scale is not None and res.boxes is not None:
        names = res.names or {}
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_cls = res.boxes.cls.cpu().numpy()
        for box, cls_id in zip(boxes_xyxy, boxes_cls, strict=True):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            u, v = (x1 + x2) // 2, (y1 + y2) // 2
            z = depth_at(depth, depth_scale, u, v)
            if z is not None:
                label = f"{names.get(int(cls_id), cls_id)} z={z:.2f}m"
                cv2.putText(
                    vis,
                    label,
                    (x1, min(vis.shape[0] - 8, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
    return vis, len(res.boxes) if res.boxes is not None else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080", help="hardware server URL")
    parser.add_argument("--weights", type=Path, default=Path("data/models/best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="inference image size")
    parser.add_argument(
        "--replay", help="replay recorded cell frames folder instead of live server"
    )
    parser.add_argument("--webcam", action="store_true", help="use local webcam (index 0)")
    args = parser.parse_args(argv)

    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    out_dir = Path("data/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = None
    hw = None
    if args.webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise SystemExit("Could not open local webcam (index 0)")
    elif args.replay:
        from team_solution.sim_hw import SimHardware

        hw = SimHardware(replay=args.replay)
    else:
        hw = HardwareClient(args.url)

    print("Live YOLO viewer running — press 'q' to quit, 's' to save a snapshot.")
    try:
        while True:
            t0 = time.monotonic()
            if cap is not None:
                ok, bgr = cap.read()
                if not ok:
                    break
                color_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                depth, depth_scale = None, None
            else:
                frame = hw.rgbd()
                color_rgb = frame["color"]
                depth, depth_scale = frame.get("depth"), frame.get("depth_scale")

            vis, n_det = _annotate(
                model,
                color_rgb,
                depth=depth,
                depth_scale=depth_scale,
                conf=args.conf,
                imgsz=args.imgsz,
            )
            fps = 1.0 / max(1e-3, time.monotonic() - t0)
            cv2.putText(
                vis,
                f"detections: {n_det} | {fps:.1f} FPS | [q] quit  [s] save",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("YOLO Live (Knob & Bolt)", vis)

            key = cv2.waitKey(1 if not args.replay else 500) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snap = out_dir / f"live_{int(time.time())}.jpg"
                cv2.imwrite(str(snap), vis)
                print(f"Saved {snap}")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
