"""Find the handle / nut centre in a frame and turn it into a 3D seed for the mesh fit.

    python vision/center_detector/predict.py MODEL.pt FRAME_color.png [...]

One line per frame and target.

MODEL.pt is a trained model (it records its input features). Next to each *_color.png the
script reads *_depth.png and *_meta.json if they exist
(D455 robot frames and D405 captures both work). A target is reported only if its heatmap peak
is >= MIN_PEAK (or --min-peak); below that the model is saying "not found" and the arm must
not act on it.

From Python:  m = load(model_file);  locate(m, bgr, depth_m, meta) -> {target: Hit | None}
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


# Peak needed to report a part (10 Dec): on held-out sessions no wrong answer at these levels,
# and each sits above the worst peak of the other part's output (handle 0.32, nut 0.16).
MIN_PEAK = {"handle_center": 0.35, "nut_center": 0.2}


@dataclass
class Hit:
    pixel: tuple[float, float]  # in the input image
    peak: float  # heatmap height, 0..1: confidence
    depth_m: float | None = None  # median depth round the pixel
    point_cam: list[float] | None = None  # metres, camera frame
    point_base: list[float] | None = None  # metres, robot base frame (wrist D455 frames)


def load(model_file: Path):
    ckpt = torch.load(model_file, map_location="cpu")
    os.environ["FEATURES"] = ckpt.get("features", "rgb_lpf_hpf")
    sys.path.insert(0, str(HERE))
    import train_center_detector as t  # reads FEATURES at import

    net = t.Net()
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    return t, net.eval()


def deproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, k: dict) -> np.ndarray:
    """Pixel + depth -> camera point, with the RealSense inverse Brown-Conrady model
    (as in the scene fusion script)."""
    x, y = (u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"]
    if str(k.get("model", "none")).lower() in ("inverse_brown_conrady", "inverse_brown-conrady"):
        c = np.asarray(k["distortion"], float)
        xo, yo = x.copy(), y.copy()
        for _ in range(10):
            r2 = x * x + y * y
            icdist = 1.0 / (1.0 + ((c[4] * r2 + c[1]) * r2 + c[0]) * r2)
            xq, yq = x / icdist, y / icdist
            dx = 2 * c[2] * xq * yq + c[3] * (r2 + 2 * xq * xq)
            dy = 2 * c[3] * xq * yq + c[2] * (r2 + 2 * yq * yq)
            x, y = (xo - dx) * icdist, (yo - dy) * icdist
    return np.column_stack((x * z, y * z, z))


def _intrinsics(meta: dict) -> tuple[dict, float]:
    """D455 sweep meta (fx, cx, distortion) or D405 capture meta (color.intrinsics, ppx)."""
    if isinstance(meta.get("color"), dict):  # a live hw.rgbd() frame has the image under "color"
        k = meta["color"]["intrinsics"]
        return (
            {
                "fx": k["fx"],
                "fy": k["fy"],
                "cx": k["ppx"],
                "cy": k["ppy"],
                "model": k["model"].removeprefix("distortion."),
                "distortion": k["coeffs"],
            },
            meta["depth"]["depth_scale_m_per_unit"],
        )
    return meta["intrinsics"], meta["depth_scale"]


def measure(hit: Hit, depth_raw: np.ndarray | None, meta: dict, z: float | None = None) -> None:
    """Fill hit's depth and 3D points from the depth round hit.pixel (median of 7 x 7 px), or
    from a distance z found another way (the ring's size)."""
    u, v = hit.pixel
    hit.depth_m = hit.point_cam = hit.point_base = None
    k_, dscale = _intrinsics(meta)
    if z is None:
        win = depth_raw[max(0, int(v) - 3) : int(v) + 4, max(0, int(u) - 3) : int(u) + 4]
        if (win > 0).sum() < 5:
            return
        z = float(np.median(win[win > 0])) * dscale
    p = deproject(np.array([u]), np.array([v]), np.array([z]), k_)[0]
    hit.depth_m, hit.point_cam = z, p.round(4).tolist()
    if meta.get("camera_mount") == "wrist" and meta.get("extrinsics") is not None:
        from team_solution.geometry import posture_to_matrix

        t_base_cam = posture_to_matrix(meta["flange_posture"]) @ np.asarray(meta["extrinsics"])
        hit.point_base = (t_base_cam[:3, :3] @ p + t_base_cam[:3, 3]).round(4).tolist()


@torch.no_grad()
def locate(
    model,
    bgr: np.ndarray,
    depth_raw: np.ndarray | None = None,
    meta: dict | None = None,
    min_peak: float | None = None,
    only: str | None = None,
) -> dict[str, Hit | None]:
    """only: the one part the task's stage allows (door shut: "handle_center", open: "nut_center").
    Then the other output is ignored, so a false nut on the lock in dim light cannot hide it."""
    t, net = model
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(t.W / w, t.H / h)
    nw, nh = round(w * scale), round(h * scale)
    canvas = np.full((t.H, t.W, 3), 96, np.uint8)
    ox, oy = (t.W - nw) // 2, (t.H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    heat = net(torch.from_numpy(t.features(canvas))[None])[0].numpy()
    out = {}
    for k, target in enumerate(t.TARGETS):
        if only is not None and target != only:
            out[target] = None
            continue
        iy, ix = np.unravel_index(heat[k].argmax(), heat[k].shape)
        fx, fy, peak = t.peak(heat[k])
        # lock or nut: where this output peaks, the other output must be weaker, else the spot is
        # the other part (both parts may be in view at once, so compare there, not image-wide)
        others = (float(heat[j, iy, ix]) for j in range(len(t.TARGETS)) if j != k)
        other = max(others) if only is None else -np.inf
        if peak < (MIN_PEAK[target] if min_peak is None else min_peak) or other >= peak:
            out[target] = None
            continue
        u, v = (fx * t.STRIDE - ox) / scale, (fy * t.STRIDE - oy) / scale
        hit = Hit((float(u), float(v)), peak)
        if depth_raw is not None and meta is not None:
            measure(hit, depth_raw, meta)
        out[target] = hit
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("frames", nargs="+", type=Path)
    ap.add_argument("--min-peak", type=float, default=None, help="one level for both parts")
    a = ap.parse_args()
    model = load(a.model)
    for f in a.frames:
        dpath = Path(str(f).replace("_color", "_depth"))
        mpath = Path(str(f).replace("_color.png", "_meta.json"))
        depth = cv2.imread(str(dpath), -1) if dpath.exists() else None
        meta = json.loads(mpath.read_text()) if mpath.exists() else None
        for target, hit in locate(model, cv2.imread(str(f)), depth, meta, a.min_peak).items():
            print(
                f"{f.name} {target}: "
                + (
                    "not found"
                    if hit is None
                    else f"px=({hit.pixel[0]:.0f},{hit.pixel[1]:.0f}) peak={hit.peak:.2f} "
                    f"depth={hit.depth_m} cam={hit.point_cam} base={hit.point_base}"
                )
            )


if __name__ == "__main__":
    main()
