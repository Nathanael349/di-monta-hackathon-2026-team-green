"""Semi-automatic ring (ellipse) labels for the lock's key cylinder, around each centre label.

    python label_rings.py   -> ring_annotations.jsonl + previews/rings_*.jpg

The ring is the outer edge of the bright metal of the key cylinder (face-on a circle, from the
side a thin ellipse). For each handle label: crop around the click, find bright-metal blobs
(Otsu), fit an ellipse to each outer contour, keep the one that contains the click and best matches
an ellipse. Every result goes on a contact sheet to be checked by eye; fix bad ones in
RING_FIXES (line -> [cx, cy, a, b, angle] in full-image px) or drop them in RING_DROP.
"""

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RING_FIXES: dict[int, list[float]] = {}
# checked on the contact sheet (10 Dec): off-centre or wrong ring
RING_DROP: set[int] = {24, 26, 32, 34, 37, 40, 45, 81}


def fit_ring(bgr, xy, r0, n_rays=90, rng=np.random.default_rng(0)):
    """r0: expected ring radius in px (14.5 mm ring at the measured depth).

    Rays from the labelled centre; on each, the strongest bright-to-dark step going outwards
    (silver ring -> black housing); RANSAC ellipse through those edge points."""
    h = int(1.4 * r0) + 3
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    polar = cv2.warpPolar(g, (h, n_rays), tuple(map(float, xy)), h, cv2.WARP_POLAR_LINEAR)
    d = np.diff(polar, axis=1)  # outward derivative, rows = angles
    d[:, : max(2, int(0.35 * r0))] = 0  # keyway near the centre; a side view squashes the ring
    d[:, int(1.2 * r0) :] = 0  # the outer bezel (about 1.5 r0) is not the 14.5 mm ring
    # outermost step at least half as strong as the ray's strongest: the ring's outer edge,
    # not the inner key face (also a bright-to-dark step, but further in)
    strong = -d >= 0.5 * (-d).max(axis=1, keepdims=True)
    idx = h - 2 - np.argmax(strong[:, ::-1], axis=1)
    r = idx.astype(float) + 0.5
    strength = -d[np.arange(n_rays), idx]
    ang = np.arange(n_rays) * 2 * np.pi / n_rays
    pts = np.column_stack((xy[0] + r * np.cos(ang), xy[1] + r * np.sin(ang))).astype(np.float32)
    ok = strength > np.percentile(strength, 30)
    pts = pts[ok]
    if len(pts) < 12:
        return None, np.inf
    best, best_in = None, None
    for _ in range(300):
        e = cv2.fitEllipse(pts[rng.choice(len(pts), 6, replace=False)])
        (cx, cy), (w, hh), an = e
        if min(w, hh) < 4 or not 1.6 * r0 < max(w, hh) < 2.4 * r0:
            continue
        c, s_ = np.cos(np.radians(an)), np.sin(np.radians(an))
        q = pts - (cx, cy)
        u, v = q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c
        rho = np.sqrt((u / (w / 2)) ** 2 + (v / (hh / 2)) ** 2)
        inl = np.abs(rho - 1) < 0.1
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = e, inl
    if best is None or best_in.sum() < 12:
        return None, np.inf
    (cx, cy), (w, hh), an = cv2.fitEllipse(pts[best_in])
    off = np.hypot(cx - xy[0], cy - xy[1])
    if off > 0.35 * max(w, hh) / 2 or not 1.6 * r0 < max(w, hh) < 2.4 * r0:
        return None, np.inf
    return [cx, cy, w / 2, hh / 2, an], 1 - best_in.mean()


RING_MM = 14.5  # inner ring of the key cylinder, measured by the team (10 Dec)


def expected_radius(r):
    """Radius in px of the 14.5 mm ring at the depth measured around the label, or None."""
    base = str(ROOT / r["image"]).replace("_color.png", "")
    if "captures/" not in r["image"] or not Path(base + "_depth.png").exists():
        return None
    meta = json.loads(Path(base + "_meta.json").read_text())
    f = (meta.get("color", {}).get("intrinsics") or meta["intrinsics"])["fx"]
    scale = meta.get("depth", {}).get("depth_scale_m_per_unit") or meta["depth_scale"]
    d = cv2.imread(base + "_depth.png", cv2.IMREAD_UNCHANGED)
    x, y = map(int, r["center"])
    w = d[max(0, y - 6) : y + 7, max(0, x - 6) : x + 7]
    if (w > 0).sum() < 10:
        return None
    return f * RING_MM / 2000 / (float(np.median(w[w > 0])) * scale)


def main():
    rows = [json.loads(s) for s in (HERE / "center_annotations.jsonl").read_text().splitlines()]
    out, tiles = [], []
    for n, r in enumerate(rows, 1):
        if r["target"] != "handle_center" or "center" not in r or n in RING_DROP:
            continue
        bgr = cv2.imread(str(ROOT / r["image"]))
        r0 = expected_radius(r)
        if r0 is None and n not in RING_FIXES:
            continue  # phone photo: no depth, so no scale for the 14.5 mm ring
        ring, score = (RING_FIXES[n], 0.0) if n in RING_FIXES else fit_ring(bgr, r["center"], r0)
        if ring is not None:
            ring = [round(v, 2) for v in ring]
            out.append(
                {
                    "line": n,
                    "r0_px": round(r0, 2) if r0 else None,
                    "image": r["image"],
                    "center": r["center"],
                    "ring": ring,
                    "capture_session": r["capture_session"],
                    "fit_score": round(score, 3),
                }
            )
        h = round(max(bgr.shape[:2]) / 14)
        x, y = map(int, r["center"])
        vis = bgr.copy()
        if ring is not None:
            cx, cy, ax1, ax2, ang = ring
            cv2.ellipse(vis, ((cx, cy), (2 * ax1, 2 * ax2), ang), (255, 255, 0), 1)
        cv2.drawMarker(vis, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
        tile = cv2.resize(vis[max(0, y - h) : y + h, max(0, x - h) : x + h], (240, 240))
        cv2.putText(tile, f"#{n}" + ("" if ring else " NONE"), (4, 20), 0, 0.6, (0, 255, 0), 2)
        tiles.append(tile)
    (HERE / "ring_annotations.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    (HERE / "previews").mkdir(exist_ok=True)
    for i in range(0, len(tiles), 24):
        part = tiles[i : i + 24] + [np.zeros_like(tiles[0])] * (-len(tiles[i : i + 24]) % 6)
        sheet = np.vstack([np.hstack(part[j : j + 6]) for j in range(0, len(part), 6)])
        cv2.imwrite(str(HERE / f"previews/rings_{i // 24 + 1}.jpg"), sheet)
    print(f"{len(out)} rings of {len(tiles)} lock labels")


if __name__ == "__main__":
    main()
