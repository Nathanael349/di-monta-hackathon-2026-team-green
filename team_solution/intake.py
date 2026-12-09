"""
Where the machine is, from its round bottle intake: the one landmark the D455 sees well from
close. The machine's front is black and returns little depth; the panel beside the intake is
flat, so ICP alone can slide the cabinet anywhere along it (slot 9.12: fits 25 cm apart from
the same view). Here: the intake's circle in the colour image (a dark disc, Hough on the
gradient, numpy only), on the plane the depth measures around it, gives the intake's centre
in the base frame; with the plane's normal, the cabinet's position and turn (it stands on the
floor: no lift or lean). ``fit_cabinet`` then refines from there.

    found = find_intake(frame, cell)          # {"centre", "normal", "radius", "px", ...} or None
    t = pose_from_intake(cell, centres, normals)   # 4x4: real = t @ CAD
"""

from __future__ import annotations

import numpy as np

from team_solution import cabinet

INTAKE_DOOR = np.array([0.25, 1.525, 0.113])  # m, door frame: the intake's centre (CAD front)
RADIUS = (0.07, 0.13)  # m: the dark disc's radius looked for (CAD 0.08, slot 9.12: 0.096)
PLANE_BAND = 0.08  # m: depth this near the CAD's door front counts for the plane
SCALE = 2  # the image is halved for the search
MAX_FROM_GUESS = 0.2  # m: a circle further from where the CAD (or the guess) has it isn't it
AGREE = 0.03  # m: frames whose intake is further than this from the others' median are left out


def intake_in_base(cell, t=None) -> np.ndarray:
    """The CAD's intake centre in the base frame (the cabinet at ``t``, None: the CAD's)."""
    c = cell if t is None else cell.moved(np.asarray(t, float))
    p, r = c.door_frame(0.0)
    return r @ INTAKE_DOOR + p


def _gray(rgb: np.ndarray) -> np.ndarray:
    g = np.asarray(rgb, float) @ [0.299, 0.587, 0.114]
    h, w = g.shape[0] // SCALE * SCALE, g.shape[1] // SCALE * SCALE
    g = g[:h, :w].reshape(h // SCALE, SCALE, w // SCALE, SCALE).mean((1, 3))
    k = np.ones(5) / 5  # box blur, both ways
    g = np.apply_along_axis(lambda x: np.convolve(x, k, "same"), 0, g)
    return np.apply_along_axis(lambda x: np.convolve(x, k, "same"), 1, g)


def find_circles(rgb: np.ndarray, r_px: tuple[float, float], best: int = 3) -> list[tuple]:
    """Dark discs on a lighter surround: ``[(u, v, r, score)]`` in full-size pixels, best
    first. ``r_px``: the radius range (full-size px)."""
    g = _gray(rgb)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    edge = mag > np.percentile(mag, 94)
    v, u = np.nonzero(edge)
    nx, ny = gx[edge] / mag[edge], gy[edge] / mag[edge]  # dark -> light: away from the centre
    h, w = g.shape
    radii = np.arange(r_px[0] / SCALE, r_px[1] / SCALE + 1, 2.0)
    acc = np.zeros((len(radii), h, w))
    for i, r in enumerate(radii):
        cu, cv = np.round(u - nx * r).astype(int), np.round(v - ny * r).astype(int)
        ok = (cu >= 0) & (cu < w) & (cv >= 0) & (cv < h)
        np.add.at(acc[i], (cv[ok], cu[ok]), 1.0)
    for i, r in enumerate(radii):  # votes per unit of circumference; smoothed
        a = acc[i] / (2 * np.pi * r)
        for axis in (0, 1):
            a = np.apply_along_axis(lambda x: np.convolve(x, np.ones(3), "same"), axis, a)
        acc[i] = a
    found = []
    for _ in range(best):
        i, cv, cu = np.unravel_index(np.argmax(acc), acc.shape)
        if acc[i, cv, cu] <= 0:
            break
        r = radii[i]
        yy, xx = np.ogrid[:h, :w]
        inside = (xx - cu) ** 2 + (yy - cv) ** 2 < (0.7 * r) ** 2
        ring = ((xx - cu) ** 2 + (yy - cv) ** 2 > (1.2 * r) ** 2) & (
            (xx - cu) ** 2 + (yy - cv) ** 2 < (1.6 * r) ** 2
        )
        dark = float(g[ring].mean() - g[inside].mean()) if inside.any() and ring.any() else 0.0
        found.append((cu * SCALE + SCALE / 2, cv * SCALE + SCALE / 2, r * SCALE,
                      float(acc[i, cv, cu]) * max(dark, 0.0)))  # fmt: skip
        near = (xx - cu) ** 2 + (yy - cv) ** 2 < r**2
        acc[:, near] = 0
    return sorted(found, key=lambda c: -c[3])


def _plane(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares plane, outliers trimmed: ``(point, unit normal, rms)``."""
    for _ in range(4):
        c = pts.mean(0)
        n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
        d = (pts - c) @ n
        keep = np.abs(d) < max(3 * d.std(), 0.002)
        if keep.all() or keep.sum() < 50:
            break
        pts = pts[keep]
    return c, n, float(d.std())


def find_intake(frame: dict, cell, t_guess=None) -> dict | None:
    """
    The intake in ``frame``: its centre (base frame) on the plane the depth measures near the
    CAD's door front (the cabinet at ``t_guess``, None: the CAD's pose), that plane's normal
    (towards the robot) and rms, the circle's radius (m) and pixel. None: no plane, or no dark
    circle of the intake's size in view.
    """
    out_dir = (cell if t_guess is None else cell.moved(t_guess)).door_frame(0.0)[1][:, 2]
    front = intake_in_base(cell, t_guess)
    cloud = cabinet.depth_cloud(frame)
    near = cloud[np.abs((cloud - front) @ out_dir) < PLANE_BAND]
    if len(near) < 200:
        return None
    d = (near - front) @ out_dir  # the dominant surface, then a plane through it
    hist, edges = np.histogram(d, bins=np.arange(-PLANE_BAND, PLANE_BAND + 1e-9, 0.005))
    peak = edges[np.argmax(hist)] + 0.0025
    near = near[np.abs(d - peak) < 0.015]
    if len(near) < 200:
        return None
    c, n, rms = _plane(near)
    lean = float(np.degrees(np.arcsin(np.clip(n[2], -1, 1))))
    n = np.array([n[0], n[1], 0.0]) / np.hypot(n[0], n[1])  # upright: the cabinet stands
    n = n if n @ out_dir > 0 else -n
    cam = cabinet.frame_flange(frame) @ cabinet.flange_cam(frame)
    k = frame["intrinsics"]
    dist = abs((c - cam[:3, 3]) @ n)  # camera to the plane
    r_px = (RADIUS[0] * k["fx"] / dist, RADIUS[1] * k["fx"] / dist)
    for u, v, r, score in find_circles(frame["color"], r_px, best=5):
        ray = cam[:3, :3] @ np.array([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], 1.0])
        s = ((c - cam[:3, 3]) @ n) / (ray @ n)
        if s <= 0 or score <= 0:
            continue
        centre = cam[:3, 3] + s * ray
        if np.linalg.norm(centre - front) > MAX_FROM_GUESS:
            continue
        return {
            "centre": centre,
            "normal": n,
            "plane_rms_mm": rms * 1000,
            "plane_lean_deg": lean,  # measured; the pose uses the plane upright
            "radius_m": float(r / k["fx"] * s * np.linalg.norm(ray)),
            "px": [float(u), float(v), float(r)],
            "score": score,
            "from_cad_mm": ((centre - front) * 1000).tolist(),
        }
    return None


def pose_from_intake(cell, centres, normals) -> np.ndarray:
    """
    ``t`` (4x4, real = ``t`` @ CAD) that puts the CAD's intake on the median of ``centres``
    (base frame) and turns its door front to face the mean of ``normals``, about the vertical
    only (the cabinet on the floor: its height and lean as in the CAD). Finds further than
    ``AGREE`` from the median are left out.
    """
    centres, normals = np.asarray(centres, float), np.asarray(normals, float)
    c = np.median(centres, axis=0)
    ok = np.linalg.norm(centres - c, axis=1) < AGREE
    if ok.any():
        c, n = np.median(centres[ok], axis=0), np.mean(normals[ok], axis=0)
    else:
        n = np.mean(normals, axis=0)
    cad_c, cad_n = intake_in_base(cell), cell.door_frame(0.0)[1][:, 2]
    yaw = np.arctan2(n[1], n[0]) - np.arctan2(cad_n[1], cad_n[0])
    ca, sa = np.cos(yaw), np.sin(yaw)
    t = np.eye(4)
    t[:3, :3] = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]
    moved = t[:3, :3] @ cad_c
    t[:3, 3] = [c[0] - moved[0], c[1] - moved[1], cad_c[2] - moved[2]]  # z: as in the CAD
    return t
