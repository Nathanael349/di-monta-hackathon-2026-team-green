"""In the slot: does the detector (and the ring) work on the live wrist camera?

    python vision/center_detector/live_check.py              # one frame from the cell
    python vision/center_detector/live_check.py -n 5 --every 2

Per frame: prints what was found (pixel, confidence, depth distance, ring distance, base-frame
point) and saves the frame (colour, depth, meta, like GUI -> Save frame) plus an overlay picture
to live_check/<time>/, so every check is also training data for later. Needs torch, torchvision
and opencv on the PC that runs it (CPU is enough).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import predict  # noqa: E402
import ring  # noqa: E402


def check(hw, detector, ring_model, out: Path) -> dict:
    f = hw.rgbd()
    bgr = cv2.cvtColor(np.asarray(f["color"]), cv2.COLOR_RGB2BGR)
    depth = np.asarray(f["depth"])
    hits = predict.locate(detector, bgr, depth, f)
    stamp = time.strftime("%H%M%S")
    meta = {k: v for k, v in f.items() if k not in ("color", "depth")}
    cv2.imwrite(str(out / f"{stamp}_color.png"), bgr)
    cv2.imwrite(str(out / f"{stamp}_depth.png"), depth.astype(np.uint16))
    (out / f"{stamp}_meta.json").write_text(
        json.dumps(meta, default=lambda o: np.asarray(o).tolist())
    )
    vis, report = bgr.copy(), {"frame": stamp}
    for target, hit in hits.items():
        if hit is None:
            report[target] = "not found"
            continue
        u, v = hit.pixel
        cv2.drawMarker(vis, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        r = {
            "pixel": [round(u), round(v)],
            "confidence": round(hit.peak, 2),
            "depth_m": hit.depth_m and round(hit.depth_m, 3),
            "point_base_m": hit.point_base,
        }
        if target == "handle_center":
            rg = ring.locate(ring_model, bgr, hit.pixel, f["intrinsics"]["fx"])
            (cx, cy), (a, b) = rg.center, rg.axes
            cv2.ellipse(vis, ((cx, cy), (2 * a, 2 * b), rg.angle), (255, 255, 0), 2)
            r["ring_px"] = [round(cx, 1), round(cy, 1), round(2 * a, 1)]
            r["ring_distance_m"] = round(rg.distance_m, 3)
        report[target] = r
    cv2.imwrite(str(out / f"{stamp}_overlay.jpg"), vis)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("-n", type=int, default=1, help="frames to check")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    a = ap.parse_args()
    from team_solution.hw_client import HardwareClient

    out = HERE.parents[1] / "live_check" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    detector, ring_model = predict.load(HERE / "center_detector.pt"), ring.load()
    hw = HardwareClient(a.url)
    for i in range(a.n):
        print(json.dumps(check(hw, detector, ring_model, out)), flush=True)
        if i + 1 < a.n:
            time.sleep(a.every)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
