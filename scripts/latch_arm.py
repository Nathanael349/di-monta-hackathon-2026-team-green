# ruff: noqa: E501  (report lines are long on purpose)
"""
The door catch on an arm from the robot table. CALCULATED and SIMULATED geometry only.

    .venv/bin/python scripts/latch_arm.py              position, tolerances, stiffness
    .venv/bin/python scripts/latch_arm.py collisions   against the nut, removal and carry paths

Base frame, metres. Cabinet leaning 4 deg to the lock side (tilt_side 4, back 0), which differs
from cell_model's defaults; cell_model itself is not changed. Machine position is tape and photo
(+-4 cm): rerun after cell_fit (it is read automatically from data/cell_fit.json).
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from team_solution import cell_model as c

G = 9.81
LEAN = {"tilt_back_deg": 0.0, "tilt_side_deg": 4.0, "door_open": 90.0}
FROM_HINGE = c.DOOR_W - 0.05  # the catch: 5 cm in from the free edge
OVERLAP = 0.020  # catch face above the door's bottom edge
FACE_W = 0.050
CLEAR = 0.025  # arm's top below the door's bottom edge
ARM = 0.030  # 30 x 30 profile
TABLE_EDGE_Y = -c.BASE_TO_EDGE
TABLE_TOP = -c.BASE_PLATE
A_NUT = c.STUD_FROM_HINGE


def config(**change) -> dict:
    base = dict(c.settings(), **LEAN)
    return dict(base, **change)


def world(cfg, from_hinge, height, depth, door=None):
    door = cfg["door_open"] if door is None else door
    heading = np.radians(cfg["machine_yaw"] - 90 - door)
    return np.array(c.to_world(c.door_point(from_hinge, height, depth), cfg, heading))


def unit(v):
    return v / np.linalg.norm(v)


def catch(cfg=None) -> dict:
    cfg = cfg or config()
    face = world(cfg, FROM_HINGE, OVERLAP / 2, 0.0)
    into_door = unit(
        world(cfg, FROM_HINGE, OVERLAP / 2, 0.0) - world(cfg, FROM_HINGE, OVERLAP / 2, 1.0)
    )
    closing = unit(world(cfg, FROM_HINGE, OVERLAP / 2, 0, cfg["door_open"] - 1) - face)
    bottom = world(cfg, FROM_HINGE, 0.0, 0.0)
    arm_z = bottom[2] - CLEAR - ARM / 2
    inner = face - into_door * (ARM / 2)  # arm centre line: just inside the face
    mount = np.array([inner[0], TABLE_EDGE_Y, arm_z])
    return {
        "face": face,
        "normal": into_door,
        "closing": closing,
        "door_bottom_z": bottom[2],
        "arm_end": np.array([inner[0], face[1] - 0.03, arm_z]),
        "mount": mount,
        "length": abs(face[1] - 0.03 - TABLE_EDGE_Y),
        "drop": TABLE_TOP - arm_z,
    }


def door_angle_on_catch(cfg, face) -> tuple[float, float, float]:
    """Door angle that puts its inner face on the (fixed) catch face, and where on the door that is."""

    def gap(door):
        p = world(cfg, FROM_HINGE, OVERLAP / 2, 0.0, door)
        n = unit(world(cfg, FROM_HINGE, OVERLAP / 2, 1.0, door) - p)
        return float((face - p) @ n)

    lo, hi = 60.0, 125.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if gap(lo) * gap(mid) <= 0:
            hi = mid
        else:
            lo = mid
    door = (lo + hi) / 2
    p0 = world(cfg, 0.0, OVERLAP / 2, 0.0, door)
    p1 = world(cfg, c.DOOR_W, OVERLAP / 2, 0.0, door)
    along = unit(p1 - p0)
    from_hinge = float((face - p0) @ along)
    overlap = float(face[2] + OVERLAP / 2 - world(cfg, FROM_HINGE, 0.0, 0.0, door)[2])
    return door, from_hinge, overlap


def moved_machine(shift=(0.0, 0.0), turn=0.0) -> dict:
    """The cabinet slid by `shift` and turned by `turn` deg about its own middle."""
    cfg = config()
    hinge = np.array([cfg["hinge_x"], cfg["hinge_y"]])
    middle = hinge + [-c.DOOR_W / 2, -c.CABINET_DEPTH / 2]
    a = np.radians(turn)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    hinge = middle + rot @ (hinge - middle) + shift
    return config(hinge_x=hinge[0], hinge_y=hinge[1], machine_yaw=cfg["machine_yaw"] + turn)


def report() -> None:
    cfg = config()
    k = catch(cfg)
    n = k["normal"]
    print("=== 1. the catch, door at 90 deg (CALCULATED from cell_model)")
    print(
        f"  face centre      x {k['face'][0]:+.3f}  y {k['face'][1]:+.3f}  z {k['face'][2]:+.3f} m"
    )
    print(
        f"  face normal      {n.round(3).tolist()}  (points into the door; opposes closing: dot {n @ k['closing']:+.2f})"
    )
    print(
        f"  face tilt        {np.degrees(np.arcsin(n[2])):+.1f} deg from vertical (it follows the leaning plate), width {FACE_W * 1000:.0f} mm"
    )
    print(
        f"  heading of normal in the base x-y plane {np.degrees(np.arctan2(n[1], n[0])):+.1f} deg"
    )
    print(
        f"  door bottom edge z {k['door_bottom_z']:+.3f}; face spans {OVERLAP * 1000:.0f} mm above it"
    )
    print(
        f"  arm: along base -y at x {k['mount'][0]:+.3f}, z {k['mount'][2]:+.3f} (top {CLEAR * 1000:.0f} mm under the door)"
    )
    print(
        f"  length {k['length']:.3f} m from the table's machine-side edge (y {TABLE_EDGE_Y:+.3f}); mount {k['drop'] * 1000:.0f} mm below the table top"
    )
    print(
        f"  mount x is {'inside' if abs(k['mount'][0]) <= c.TABLE_W / 2 else 'OUTSIDE'} the table's width (+-{c.TABLE_W / 2:.2f})"
    )
    # the door's bottom only matters where it passes over the arm
    low, at = 9.0, 0.0
    for door in np.arange(0, 112, 0.5):
        for fh in np.linspace(0.0, c.DOOR_W, 122):
            for depth in (0.0, -c.SHELL_LOCK):
                p = world(cfg, fh, 0.0, depth, door)
                over = (
                    abs(p[0] - k["mount"][0]) <= ARM / 2 and k["arm_end"][1] <= p[1] <= TABLE_EDGE_Y
                )
                if over and p[2] < low:
                    low, at = p[2], door
    gap = (low - k["mount"][2] - ARM / 2) * 1000
    print(
        f"  door's bottom over the arm: lowest z {low:+.3f} (door {at:.0f} deg), arm top {k['mount'][2] + ARM / 2:+.3f}: {gap:+.0f} mm clear"
    )

    print("\n=== 2a. catch placed wrongly (CALCULATED)")
    r = FROM_HINGE
    print(
        f"  1 mm of catch position = {np.degrees(0.001 / r):.3f} deg of door = {A_NUT / r:.2f} mm at the nut, {c.MODULE_FROM_HINGE / r:.2f} mm at the module's middle"
    )
    for skew in (2, 5, 10):
        shift = FACE_W / 2 * np.sin(np.radians(skew))
        print(
            f"  face skewed {skew:2d} deg: the door meets one edge, {shift * 1000:.1f} mm early = {np.degrees(shift / r):.2f} deg, {shift * A_NUT / r * 1000:.1f} mm at the nut"
        )
    print("  a taught nut pose absorbs any FIXED error: only what changes after teaching counts")

    print("\n=== 2b. machine moved after teaching, catch fixed to the table (CALCULATED)")
    nut0 = world(cfg, A_NUT, c.STUD_H, c.NUT_SEAT)
    mod0 = world(cfg, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM, 0.036)
    for name, shift, turn in (
        ("x +4 cm", (0.04, 0), 0),
        ("x -4 cm", (-0.04, 0), 0),
        ("y +4 cm (to the robot)", (0, 0.04), 0),
        ("y -4 cm", (0, -0.04), 0),
        ("turned +3 deg", (0, 0), 3.0),
        ("turned -3 deg", (0, 0), -3.0),
    ):
        m = moved_machine(shift, turn)
        door, fh, overlap = door_angle_on_catch(m, k["face"])
        nut = world(m, A_NUT, c.STUD_H, c.NUT_SEAT, door)
        mod = world(m, c.MODULE_FROM_HINGE, c.MODULE_BOTTOM, 0.036, door)
        edge = c.DOOR_W - fh
        flag = "" if 0 < edge < c.DOOR_W else "  CATCH MISSES THE DOOR"
        print(
            f"  {name:24s} door rests at {door:5.1f} deg, catch {edge * 100:4.1f} cm in from the edge, "
            f"taught nut off by {np.linalg.norm(nut - nut0) * 1000:3.0f} mm, jaws by {np.linalg.norm(mod - mod0) * 1000:3.0f} mm{flag}"
        )

    print(
        "\n=== 2c. arm bending and clamp (CALCULATED; profile and bracket values are typical, not measured)"
    )
    length = k["length"]
    e = 70e9
    gravity = 25 * G * 0.30 * np.sin(np.radians(4)) + 5 * G * c.MODULE_FROM_HINGE * np.sin(
        np.radians(4)
    )
    print(
        f"  gravity closing torque at 90 deg: {gravity:.1f} Nm (25 kg door ASSUMED + module) = {gravity / c.DOOR_W:.1f} N at the free edge"
    )
    for fc in (gravity / c.DOOR_W, 20.0, 30.0):
        load = fc * c.DOOR_W / r
        print(
            f"  closing {fc:4.1f} N at the edge -> {load:4.1f} N on the catch, {load * length:4.1f} Nm at the mount"
        )
        for pname, inertia in (("30x30", 2.8e-8), ("40x40", 9.0e-8)):
            for joint in (500.0, 3000.0):
                bend = load * length**3 / (3 * e * inertia)
                turn = load * length**2 / joint
                total = bend + turn
                dth = np.degrees(total / r)
                print(
                    f"      {pname}, mount {joint:4.0f} Nm/rad: bends {bend * 1000:4.1f} + mount gives {turn * 1000:4.1f} = {total * 1000:4.1f} mm "
                    f"= {dth:.2f} deg, {total * A_NUT / r * 1000:.1f} mm at the nut"
                )
    # slip: two bolts s apart in a T-slot, each with clamp force n
    for bolts, torque_cap in (
        ("one M8 (friction ring r 15 mm)", 0.2 * 5000 * 0.015),
        ("two M8 60 mm apart", 0.2 * 5000 * 0.060),
    ):
        worst = 30 * c.DOOR_W / r * length
        print(
            f"  clamp {bolts}: holds {torque_cap:.0f} Nm; worst load {worst:.0f} Nm -> safety {torque_cap / worst:.1f}"
        )
    print(
        "  the nut push OPENS the door: it unloads the catch. If it exceeds the closing torque the door"
    )
    print(
        "  leaves the catch and falls back. Push limit = closing force x "
        + f"{c.DOOR_W / A_NUT:.1f}"
    )
    stiff = 1 / (length**3 / (3 * e * 2.8e-8) + length**2 / 1500.0)
    for lift_deg in (1.0, 3.0):
        energy = gravity * np.radians(lift_deg)
        hit = np.sqrt(2 * energy * stiff)
        print(
            f"  door falls back {lift_deg:.0f} deg onto a 30x30 arm (1500 Nm/rad mount): peak {hit:.0f} N on the catch, "
            f"{hit * length:.0f} Nm at the mount, deflects {hit / stiff * 1000:.1f} mm"
        )


def arm_model(cfg=None):
    """cell_model's cell plus the arm and catch, from an XML copy (cell_model is not changed)."""
    cfg = cfg or config()
    k = catch(cfg)
    path = c.ARM_XML.with_name("cell_with_catch.xml")
    original = c._original_build if hasattr(c, "_original_build") else c.build
    original(cfg=cfg, xml=path)
    tree = ET.parse(path)
    body = tree.getroot().find("worldbody")
    mid = (k["mount"] + k["arm_end"]) / 2
    arm_size = f"{ARM / 2} {k['length'] / 2} {ARM / 2}"
    ET.SubElement(
        body,
        "geom",
        name="env_catcharm",
        type="box",
        size=arm_size,
        pos=" ".join(map(str, mid)),
        contype="2",
        conaffinity="1",
    )
    top = k["face"][2] + OVERLAP / 2
    low = k["mount"][2] + ARM / 2
    wedge = k["face"] - k["normal"] * 0.010
    ET.SubElement(
        body,
        "geom",
        name="env_catch",
        type="box",
        size=f"0.010 {FACE_W / 2} {(top - low) / 2}",
        pos=f"{wedge[0]} {wedge[1]} {(top + low) / 2}",
        contype="2",
        conaffinity="1",
    )
    tree.write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    c.pose(model, data, c.HOME, cfg["door_open"], c.GRIP_MAX)
    return model, data


def collisions() -> None:
    import contextlib
    import io
    import json

    import carry
    import module_physics as mp

    original = c.build
    c._original_build = original

    def with_arm(cfg=None, xml=None):
        full = dict(c.settings(), **(cfg or {}))
        return arm_model(full)

    print("=== 3. does anything hit the arm or catch? (SIMULATED poses in cell_model + arm)")
    model, data = arm_model()
    # sanity: fingertips put into the middle of the arm must be reported, or "clear" means nothing
    k = catch()
    middle = (k["mount"] + k["arm_end"]) / 2
    rng = np.random.default_rng(0)
    seen: set[str] = set()
    for attempt in range(40):
        seed = np.array(c.HOME) if attempt == 0 else rng.uniform(-np.pi, np.pi, 6)
        q = c.ik(c.matrix_to_posture(_down_at(middle)), seed, [0, 0, c.FINGERTIP, 0, 0, 0], 200)
        if q is not None:
            c.pose(model, data, q, 0.0)  # door shut, so only the arm is down there
            seen = c.touching(model, data)
            if "catcharm" in seen:
                break
    if "catcharm" not in seen:
        raise SystemExit(f"self-check failed: the arm is not being detected (saw {seen})")
    print("  self-check: fingertips put into the arm are reported:", ", ".join(sorted(seen)))
    c.pose(model, data, c.HOME, 90.0)
    print(" ", c.reach(model, data, "nut"))
    q_nut = np.array([data.joint(f"{j}_joint").qpos[0] for j in c.JOINTS])
    hits = set()
    for s in np.linspace(0, 1, 200):
        c.pose(model, data, np.array(c.HOME) + (q_nut - np.array(c.HOME)) * s)
        hits |= c.touching(model, data) - {"nut", "stud", "handle"}
    print(f"  nut: joint move home -> nut posture touches {sorted(hits) or 'nothing'}")
    c.pose(model, data, c.HOME, 0.0)
    print(" ", c.reach(model, data, "handle"), "(door shut)")

    c.build = with_arm
    try:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            mp.reach(mp.P(), mp.P().crank)
        print("  jaws from below:", buffer.getvalue().strip().splitlines()[0])
        path = json.loads(carry.OUT.read_text())
        print("  carry path:", sorted(carry.verify(path)) or "touches nothing")
        for shift in ((0.04, 0), (-0.04, 0)):
            print(
                f"  carry path, machine {shift[0] * 100:+.0f} cm in x:",
                sorted(carry.verify(path, shift)) or "touches nothing",
            )
    finally:
        c.build = original


def _down_at(point):
    t = np.eye(4)
    t[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t[:3, 3] = point
    return t


if __name__ == "__main__":
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from team_solution.geometry import ik, matrix_to_posture

    c.ik, c.matrix_to_posture = ik, matrix_to_posture
    collisions() if sys.argv[1:] == ["collisions"] else report()
