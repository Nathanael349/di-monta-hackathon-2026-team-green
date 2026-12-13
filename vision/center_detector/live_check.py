"""In the slot: does the detector (and the ring) work on the live wrist camera?

    python vision/center_detector/live_check.py              # one frame from the cell
    python vision/center_detector/live_check.py -n 5 --every 2
    python vision/center_detector/live_check.py --realsense -n 20   # D405/D455 on this PC's USB
    python vision/center_detector/live_check.py --realsense --live  # window, s saves a frame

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
    report, vis = detect(f, detector, ring_model)
    save(f, vis, out, report["frame"])
    return report


def save(f: dict, vis, out: Path, stamp: str) -> None:
    """Colour, depth, meta (like GUI -> Save frame) and the overlay."""
    meta = {k: v for k, v in f.items() if k not in ("color", "depth")}
    bgr = cv2.cvtColor(np.asarray(f["color"]), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out / f"{stamp}_color.png"), bgr)
    cv2.imwrite(str(out / f"{stamp}_depth.png"), np.asarray(f["depth"]).astype(np.uint16))
    (out / f"{stamp}_meta.json").write_text(
        json.dumps(meta, default=lambda o: np.asarray(o).tolist())
    )
    cv2.imwrite(str(out / f"{stamp}_overlay.jpg"), vis)


# the ring's size-distance vs the depth, relative: its distance is 4 % off (median), 20 % at worst
SIZE_TOL = 0.35


def detect(f: dict, detector, ring_model) -> tuple[dict, np.ndarray]:
    """Both models on one frame: the report and an overlay picture (BGR)."""
    bgr = cv2.cvtColor(np.asarray(f["color"]), cv2.COLOR_RGB2BGR)
    depth = np.asarray(f["depth"])
    hits = predict.locate(detector, bgr, depth, f)
    vis, report = bgr.copy(), {"frame": time.strftime("%H%M%S")}
    for target, hit in hits.items():
        if hit is None:
            report[target] = "not found"
            continue
        r = {"confidence": round(hit.peak, 2)}
        if target == "handle_center":
            # the ring's centre is the lock point (sharper than the detector's, which drifts to
            # the rim highlight on side views); the detector only seeds the crop
            seed = hit.pixel
            rg = ring.locate(ring_model, bgr, seed, f["intrinsics"]["fx"])
            (cx, cy), (a, b) = rg.center, rg.axes
            cv2.ellipse(vis, ((cx, cy), (2 * a, 2 * b), rg.angle), (255, 255, 0), 2)
            cv2.drawMarker(vis, (int(seed[0]), int(seed[1])), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
            r["seed_px"] = [round(seed[0], 1), round(seed[1], 1)]
            r["ring_px"] = [round(cx, 1), round(cy, 1), round(2 * a, 1)]
            r["ring_distance_m"] = round(rg.distance_m, 3)
            if np.hypot(cx - seed[0], cy - seed[1]) <= ring.REACH:
                hit.pixel = (cx, cy)
                predict.measure(hit, depth, f)
                if hit.depth_m is None:  # D455 closer than ~0.5 m: holes; the ring's size instead
                    predict.measure(hit, None, f, z=rg.distance_m)
                    r["depth_from"] = "ring"
                elif abs(rg.distance_m / hit.depth_m - 1) > SIZE_TOL:
                    # a lock-sized ring at a depth where the lock would look far smaller or larger:
                    # not the lock (11.12., pose2: a slot in the fence, ring 0.30 m, depth 2.56 m)
                    report[target] = (f"not found: the ring's size says {rg.distance_m:.2f} m, "
                                      f"the depth {hit.depth_m:.2f} m")  # fmt: skip
                    continue
            else:  # the ring sits on something else: keep the detector's point
                r["ring_far"] = True
        u, v = hit.pixel
        cv2.drawMarker(vis, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        r.update(
            pixel=[round(u, 1), round(v, 1)],
            depth_m=hit.depth_m and round(hit.depth_m, 3),
            point_base_m=hit.point_base,
        )
        report[target] = r
    return report, vis


def live(hw, detector, ring_model, out: Path) -> None:
    """A window that keeps detecting; s saves the current frame, q or Esc quits."""
    import tkinter as tk

    from PIL import Image, ImageTk

    root, state = tk.Tk(), {}
    root.title("live detection: s = save, q = quit")
    view = tk.Label(root)
    view.pack()
    text = tk.Label(root, font=("monospace", 13), justify="left", anchor="w")
    text.pack(fill="x")

    def line(name, r):
        if not isinstance(r, dict):
            return f"{name:5} -"
        s = f"{name:5} conf {r['confidence']:.2f}  depth {r['depth_m'] or 0:.3f} m"
        return s + (f"  ring {r['ring_distance_m']:.3f} m" if "ring_distance_m" in r else "")

    def tick():
        t0 = time.time()
        f = hw.rgbd()
        report, vis = detect(f, detector, ring_model)
        state.update(f=f, vis=vis, report=report)
        rgb = cv2.cvtColor(cv2.resize(vis, (960, 540)), cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        view.configure(image=img)
        view.image = img
        text.configure(
            text=f"{line('LOCK', report['handle_center'])}\n"
            f"{line('NUT', report['nut_center'])}\n{1 / (time.time() - t0):.1f} fps"
        )
        root.after(1, tick)

    def keep(_):
        out.mkdir(parents=True, exist_ok=True)
        save(state["f"], state["vis"], out, state["report"]["frame"])
        print(json.dumps(state["report"]), flush=True)

    root.bind("s", keep)
    root.bind("q", lambda _: root.destroy())
    root.bind("<Escape>", lambda _: root.destroy())
    root.after(1, tick)
    root.mainloop()


class RealSense:
    """A RealSense on this PC's USB, posing as hw for check(): no robot, so no base-frame point."""

    def __init__(self):
        import pyrealsense2 as rs

        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 5)  # 5 fps: fits USB 2 too
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 5)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        k = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.k = {
            "fx": k.fx,
            "fy": k.fy,
            "cx": k.ppx,
            "cy": k.ppy,
            "model": "brown_conrady",
            "distortion": list(k.coeffs),
        }
        for _ in range(10):  # let auto-exposure settle
            self.pipe.wait_for_frames()

    def rgbd(self) -> dict:
        fs = self.align.process(self.pipe.wait_for_frames())
        return {
            "color": np.asanyarray(fs.get_color_frame().get_data()).copy(),
            "depth": np.asanyarray(fs.get_depth_frame().get_data()).copy(),
            "intrinsics": self.k,
            "depth_scale": self.scale,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("-n", type=int, default=1, help="frames to check")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    ap.add_argument("--realsense", action="store_true", help="camera on this USB, not the cell")
    ap.add_argument("--live", action="store_true", help="window that keeps detecting (s saves)")
    a = ap.parse_args()

    out = HERE.parents[1] / "live_check" / time.strftime("%Y%m%d_%H%M%S")
    detector, ring_model = predict.load(HERE / "center_detector.pt"), ring.load()
    if a.realsense:
        hw = RealSense()
    else:
        from team_solution.hw_client import HardwareClient

        hw = HardwareClient(a.url)
    if a.live:
        live(hw, detector, ring_model, out)
        return
    out.mkdir(parents=True)
    for i in range(a.n):
        print(json.dumps(check(hw, detector, ring_model, out)), flush=True)
        if i + 1 < a.n:
            time.sleep(a.every)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
