"""
Where the machine really is, from points touched with the robot.

    python -m team_solution.cell_fit data/points_<...>.json --tip 0.20

In the slot, clamp a pointed probe in the gripper, measure flange -> probe tip (--tip, m), touch
the features below and save each as a point whose name ends in `fit_<open|closed>_<feature>`,
e.g. `green_fit_open_stud_tip`. Then "Save points (JSON)". Teach them again if the machine may
have moved. "open" points must all be at the same door angle.

closed:  front_free_top, front_hinge_top (outer front, top corners), handle (its outer face)
open:    stud_tip, free_top (top corner of the lock edge, at the inner plate), handle
Two or more per door state; more is better. Writes data/cell_fit.json for cell_model.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from team_solution import cell_model as c
from team_solution.geometry import fk_matrix
from team_solution.sim_hw import SimHardware

FEATURES = {  # in the door frame, see cell_model.door_point
    "stud_tip": c.door_point(c.STUD_FROM_HINGE, c.STUD_H, c.STUD_TIP),
    "free_top": c.door_point(c.DOOR_W, c.DOOR_H),
    "handle": c.door_point(c.DOOR_W + c.HANDLE_SIZE[1], c.LOCK_H, -c.HANDLE_DEPTH),
    "front_free_top": c.door_point(c.DOOR_W, c.DOOR_H, -c.SHELL_TOP),
    "front_hinge_top": c.door_point(0.0, c.DOOR_H, -c.SHELL_TOP),
}


TOUCH_NOISE = 0.005  # m: a hand-jogged touch, plus the nominal kinematics
WORST_OK_MM = 15.0


def touched(points: list[dict], tip: float) -> list[tuple[str, str, np.ndarray]]:
    """(door state, feature, probe tip in the base frame) for every fit point."""
    found = []
    for p in points:
        _, sep, rest = p["name"].partition("fit_")
        if not sep:
            continue
        state, _, feature = rest.partition("_")
        if state not in ("open", "closed") or feature not in FEATURES:
            raise ValueError(f"{p['name']}: expected fit_<open|closed>_<{'|'.join(FEATURES)}>")
        t = fk_matrix(p["joints"])  # nominal kinematics: a few mm
        found.append((state, feature, t[:3, 3] + tip * t[:3, 2]))
    return found


def fit(found: list[tuple[str, str, np.ndarray]]) -> tuple[dict, dict[str, float], dict]:
    """
    Least squares for the hinge position, lean and door heading. Returns (cfg, error mm per
    point, spread per fitted value: about 95 % of the time the truth is within it).
    """
    states = sorted({s for s, _, _ in found})
    for s in states:
        if sum(f[0] == s for f in found) < 2:
            raise ValueError(f"door {s}: need at least two points")
    if not states:
        raise ValueError("no fit points")

    def residual(x: np.ndarray) -> np.ndarray:
        out = []
        for state, feature, measured in found:
            cfg = dict(c.DEFAULTS, hinge_x=x[0], hinge_y=x[1], dz=x[2])
            cfg.update(tilt_back_deg=x[3], tilt_side_deg=x[4])
            heading = x[5 + states.index(state)]
            out.extend(c.to_world(FEATURES[feature], cfg, heading) - measured)
        return np.array(out)

    start = {"closed": -90.0, "open": -180.0}
    keys = ("hinge_x", "hinge_y", "dz", "tilt_back_deg", "tilt_side_deg")
    x = np.array([c.DEFAULTS[k] for k in keys] + [np.radians(start[s]) for s in states])

    def jacobian(free: list[int]) -> np.ndarray:
        r = residual(x)
        steps = np.eye(len(x))[free] * 1e-6
        return np.column_stack([(residual(x + e) - r) / 1e-6 for e in steps])

    # the lean is only measured if the points can tell it apart (spread in height and across)
    free = list(range(len(x)))
    sizes = np.linalg.svd(jacobian(free), compute_uv=False)
    if len(found) * 3 <= len(x) or sizes[-1] < 1e-3 * sizes[0]:
        free = [i for i in free if i not in (3, 4)]
    for _ in range(30):
        x[free] -= np.linalg.lstsq(jacobian(free), residual(x), rcond=None)[0]

    heading = {s: np.degrees(x[5 + i]) for i, s in enumerate(states)}
    wrap = lambda d: float((d + 180) % 360 - 180)  # noqa: E731
    cfg = {k: float(x[i]) for i, k in enumerate(keys)}
    if "closed" in heading:
        cfg["machine_yaw"] = wrap(heading["closed"] + 90)
    if "open" in heading:  # without closed points the cabinet is assumed square to the robot
        cfg["door_open"] = wrap(cfg.get("machine_yaw", 0.0) - 90 - heading["open"])
    errors = np.linalg.norm(residual(x).reshape(-1, 3), axis=1) * 1000
    names = [f"{s}_{f}" for s, f, _ in found]

    # how far touch errors can move each value, even when the points agree well
    r = residual(x)
    dof = len(r) - len(free)
    noise = max(TOUCH_NOISE, float(np.sqrt(r @ r / dof)) if dof > 0 else 0.0)
    j = jacobian(free)
    cov = np.zeros((len(x), len(x)))
    cov[np.ix_(free, free)] = noise**2 * np.linalg.pinv(j.T @ j)
    sd = np.sqrt(np.diag(cov))
    spread = {k: float(2 * sd[i]) for i, k in enumerate(keys) if i in free}
    closed = 5 + states.index("closed") if "closed" in states else None
    if closed is not None:
        spread["machine_yaw"] = float(2 * np.degrees(sd[closed]))
    if "open" in states:
        i = 5 + states.index("open")
        var = cov[i, i]
        if closed is not None:
            var += cov[closed, closed] - 2 * cov[i, closed]
        spread["door_open"] = float(2 * np.degrees(np.sqrt(var)))
    return cfg, dict(zip(names, errors.round(1).tolist(), strict=True)), spread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", help="points JSON or YAML from the cell")
    parser.add_argument("--tip", type=float, required=True, help="flange -> probe tip, m")
    args = parser.parse_args()
    cfg, errors, spread = fit(touched(SimHardware(points=args.points).points(), args.tip))
    for name, mm in errors.items():
        print(f"  {name:24s} off by {mm:6.1f} mm")
    if max(errors.values()) > WORST_OK_MM:
        raise SystemExit(
            f"NOT saved, over {WORST_OK_MM:.0f} mm: a touched point, a dimension in cell_model.py "
            "or the hinge side is wrong. Any earlier fit is still in place."
        )
    for key, value in cfg.items():
        if key not in spread:
            print(f"  {key:14s} {value:8.3f}   not measured by these points: the default")
        elif key.endswith(("_x", "_y", "dz")):
            print(f"  {key:14s} {value:8.3f} m   +- {spread[key] * 100:.1f} cm")
        else:
            print(f"  {key:14s} {value:8.2f} deg +- {spread[key]:.1f} deg")
    c.FIT.write_text(json.dumps(cfg, indent=2))
    print(f"saved {c.FIT}")


if __name__ == "__main__":
    main()
