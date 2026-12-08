"""
The two custom 2FG7 fingers for the removal tool, as printable STL files.

    .venv/bin/python scripts/fingers.py                 writes data/cad/finger_front.stl, _back.stl
    .venv/bin/python scripts/fingers.py --bend 30       after measuring the cross bar (bar + 5)

Dimensions match scripts/module_physics.py. Coordinates (mm): x = finger travel, + towards the robot, 0 = middle between the jaws;
y = across the travel, along the module's bottom edge; z up from the platform.
Mounting from the 2FG7 datasheet pages 5 and 6: on each platform two M4 screws side by side
ACROSS the travel (14.8 apart in y), through holes counterbored 7.3 x 3.1, on a foot about
15.5 long (x) by 27.4 wide (y). The two 3 mm locating pins are left out.

THE GRIPPER WIDTH sets the jaw gap. From the datasheet's two mounting ranges, the platform
centres are (width - 15) apart on this cell, so 72 mm between the jaws needs a command of about
65 mm (the jaws stand outside the platforms). Command it, MEASURE the gap, adjust until it is 72.

MEASURE THE MODULE'S BOTTOM EDGE BEFORE PRINTING. An earlier version had a 57 mm gap, taken from
cell_model's module, whose depth is squeezed: these jaws would not have gone onto the real edge.
Gap = the module's depth over the bottom 6 cm + 5. The scan says 65 to 67; nobody has taped it
there (the 6.5 cm in the team's notes is a side rim), so 72 is an estimate.

NOT test-printed, NOT checked against the real gripper. Print a 5 mm slice of the base first and
see that the screws line up. Print lying on a side face (y), PETG, 4 walls, 40 % infill or more.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

GAP = 72.0  # between the jaw faces: edge profile 67 + 2.5 each side. MEASURE the real edge (--gap)
WALL = 6.0  # jaw thickness
HALF_Y = 50.0  # half the jaws' width
LEDGE_TOP = 20.0  # above the finger platform
LEDGE = 15.0  # reach under the module from each jaw
FOOT_LEN, FOOT_UP, LEDGE_THICK = 16.0, 2.0, 8.0
JAW_UP, FLARE = 60.0, 12.0
BASE_HALF_Y, BASE_T = 13.7, 8.0  # mounting foot: 27.4 wide (y)
HOLE_SPACING, HOLE, BORE, BORE_DEPTH = 14.8, 4.3, 7.3, 3.1
PLATFORM_X = 25.0  # each platform from the gripper axis, at the design width (about 65 mm)
FOOT_HALF_X, BELLOW_CLEAR = 7.75, 3.0  # mounting foot; nothing else comes this near the bellow
STEP = 0.5  # voxel size


def finger(side: int, bend: float, travel: float = 0.0):
    """
    Occupancy test for one finger. side +1 = front (robot side), -1 = back (door side).
    `travel`: the finger moved outwards by this much from the design width.
    """
    face = side * GAP / 2  # inner jaw face
    platform = bend + side * PLATFORM_X  # the gripper axis sits `bend` towards the robot
    ledge_low = LEDGE_TOP - LEDGE_THICK
    arm_top = ledge_low - 2.0  # under the module, so the other finger's ledge never rubs it

    def inside(x, y, z):
        x = x - side * travel
        u = side * (x - face)  # outwards from the inner jaw face
        narrow = np.abs(y) <= BASE_HALF_Y
        wide = np.abs(y) <= HALF_Y
        # jaw wall
        solid = wide & (u >= 0) & (u <= WALL) & (z >= ledge_low) & (z <= LEDGE_TOP + JAW_UP)
        # flared mouth: a 45 degree plate above the jaw
        rise = z - (LEDGE_TOP + JAW_UP)
        solid |= wide & (rise >= 0) & (rise <= FLARE) & (u >= rise) & (u <= rise + WALL)
        # ledge under the module: a thin bar, with a raised foot at each end
        reach = (u <= 0) & (u >= -LEDGE)
        solid |= wide & reach & (z >= ledge_low) & (z <= LEDGE_TOP - FOOT_UP)
        feet = wide & (np.abs(y) >= HALF_Y - FOOT_LEN)
        solid |= feet & reach & (z >= ledge_low) & (z <= LEDGE_TOP)
        # mounting foot on the platform: the only part that touches the gripper
        foot = narrow & (np.abs(x - platform) <= FOOT_HALF_X) & (z >= 0) & (z <= BASE_T)
        # the bent arm from the foot to the jaw, held clear of the bellow
        a, b = sorted((platform, face + side * WALL / 2))
        along = narrow & (x >= a) & (x <= b) & (z >= BELLOW_CLEAR)
        arm = along & (u >= 0) & (z <= LEDGE_TOP)  # outside the jaw: full height
        arm |= along & (u < 0) & (z <= arm_top)  # under the module: low
        solid |= foot | arm
        # screws side by side across the travel, with counterbores and a way for the driver
        for dy in (-HOLE_SPACING / 2, HOLE_SPACING / 2):
            r = np.hypot(x - platform, y - dy)
            solid &= ~((r <= HOLE / 2) & (z >= 0))
            solid &= ~((r <= BORE / 2) & (z >= BASE_T - BORE_DEPTH))
        return solid

    return inside


def clash(bend: float) -> list[str]:
    """The two fingers against each other, a little either side of the design width."""
    xs = np.arange(-50, bend + 45, 0.5)
    ys = np.arange(-HALF_Y, HALF_Y + 0.5, 1.0)
    zs = np.arange(0, LEDGE_TOP + JAW_UP + FLARE, 0.5)
    grid = np.meshgrid(xs, ys, zs, indexing="ij")
    out = []
    for gap in (-4.0, -2.0, 0.0, 2.0, 6.0):  # change of the jaw gap, mm
        front, back = finger(1, bend, gap / 2), finger(-1, bend, gap / 2)
        a, b = front(*grid), back(*grid)
        # closer than 1 mm counts: grow the front finger by one millimetre up and down
        grown = a | front(grid[0], grid[1], grid[2] + 1.0) | front(grid[0], grid[1], grid[2] - 1.0)
        n = int((grown & b).sum())
        if n:
            out.append(f"jaw gap {GAP + gap:.0f} mm: fingers within 1 mm of each other ({n} cells)")
    return out


def voxels(inside, lo, hi):
    axes = [np.arange(a + STEP / 2, b, STEP) for a, b in zip(lo, hi, strict=True)]
    grid = np.meshgrid(*axes, indexing="ij")
    return inside(*grid), np.array(lo, float)


def write_stl(path: Path, solid: np.ndarray, origin: np.ndarray) -> int:
    """Surface of the voxel solid as binary STL (outward normals)."""
    padded = np.pad(solid, 1)
    triangles = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (1, -1):
            exposed = padded & ~np.roll(padded, -sign, axis=axis)
            index = np.argwhere(exposed) - 1
            if not len(index):
                continue
            base = origin + index * STEP
            base[:, axis] += STEP if sign > 0 else 0
            du = np.zeros(3)
            dv = np.zeros(3)
            du[u], dv[v] = STEP, STEP
            quad = [base, base + du, base + du + dv, base + dv]
            if sign < 0:
                quad = quad[::-1]
            normal = np.zeros(3)
            normal[axis] = sign
            for tri in ((0, 1, 2), (0, 2, 3)):
                block = np.zeros(
                    len(index), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]
                )
                block["n"] = normal
                block["v"] = np.stack([quad[i] for i in tri], axis=1)
                triangles.append(block)
    data = np.concatenate(triangles)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(data)) + data.tobytes())
    return len(data)


def check(inside, side: int, bend: float) -> list[str]:
    """Does the solid have what the physics assumed? Sampled at points."""

    def at(x, y, z) -> bool:
        return bool(inside(np.array(x, float), np.array(y, float), np.array(z, float)))

    face = side * GAP / 2
    platform = bend + side * PLATFORM_X
    wants = {
        "jaw face where the physics has it": at(face + side * 0.3, 20, 50)
        and not at(face - side * 0.3, 20, 50),
        "foot under the module at each end": at(face - side * 10, 45, 19.5)
        and at(face - side * 10, -45, 19.5),
        "no foot in the middle (module rests on the ends)": not at(face - side * 10, 0, 19.5),
        "flare opens outwards": at(face + side * 10, 20, 90) and not at(face + side * 2, 20, 90),
        "screw holes side by side across the travel": not at(platform, HOLE_SPACING / 2, 1)
        and not at(platform, -HOLE_SPACING / 2, 1),
        "screw head seat solid": at(platform, HOLE_SPACING / 2 + 3.0, 3),
        "solid between the two screws": at(platform, 0, 3),
        "only the foot touches the platform": not at(platform + FOOT_HALF_X + 2, 0, 1)
        and not at(face + side * 2, 0, 1),
        "foot joined to the jaw by the arm": all(
            at(x, 0, 6) for x in np.linspace(platform - side * 5, face + side * 3, 40)
        ),
        "nothing inside the module's place": not at(face - side * 8, 0, 40),
    }
    return [name for name, ok in wants.items() if not ok]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bend", type=float, default=40.0, help="mm, cross bar depth + 5")
    parser.add_argument("--gap", type=float, default=GAP, help="mm between the jaws: edge + 5")
    parser.add_argument("--out", default="data/cad")
    args = parser.parse_args()
    globals()["GAP"] = args.gap
    problems = clash(args.bend)
    if problems:
        raise SystemExit("the two fingers collide: " + "; ".join(problems))
    print(
        f"fingers checked against each other at jaw gaps {GAP - 4:.0f} to {GAP + 6:.0f} mm: no contact"
    )
    for name, side in (("front", 1), ("back", -1)):
        inside = finger(side, args.bend)
        failed = check(inside, side, args.bend)
        if failed:
            raise SystemExit(f"{name} finger: geometry check failed: {failed}")
        platform = args.bend + side * PLATFORM_X
        face = side * GAP / 2
        xs = [face - side * LEDGE, face + side * (WALL + FLARE), platform - 9, platform + 9]
        lo = (np.floor(min(xs)) - 1, -HALF_Y - 1, -1.0)
        hi = (np.ceil(max(xs)) + 1, HALF_Y + 1, LEDGE_TOP + JAW_UP + FLARE + 1)
        solid, origin = voxels(inside, lo, hi)
        path = Path(args.out) / f"finger_{name}.stl"
        n = write_stl(path, solid, origin)
        size = (np.ptp(np.argwhere(solid), axis=0) + 1) * STEP
        volume = solid.sum() * STEP**3 / 1000
        print(
            f"{path}: {size.round(0).tolist()} mm, {volume:.0f} cm3 (about {volume * 1.27 * 0.7:.0f} g printed), {n} triangles"
        )
    print(
        "geometry checks passed. Not test-printed. Command the gripper to about 65 mm, then measure the jaw gap."
    )


if __name__ == "__main__":
    main()
