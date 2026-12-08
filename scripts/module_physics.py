"""
Contact physics of taking the module off, as the team described it:
nut off -> gravity swings it from 4 deg to plumb -> pull the bottom further -> push up to unhook.

    .venv/bin/python scripts/module_physics.py               nominal run + checks
    .venv/bin/python scripts/module_physics.py sweep         the parameter sweep
    .venv/bin/python scripts/module_physics.py support       what holds the arm needs

MuJoCo, door frame (x out of the inner plate, y towards the hinge, z up from the floor). The
module is a free body on two pins in upward-open notches; nothing about its motion is commanded.
The tool is a pair of jaws that come from below, with a ledge under the module's edge, driven
through explicit springs so that contact forces are not solver stiffness.

PHOTO = read off data/photos (+-50 %), GUESS = not visible there. No videos on purpose.
"""

# ruff: noqa: E501  (report lines are long on purpose)
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from team_solution import cell_model as c

G = 9.81


@dataclass(frozen=True)
class P:
    lean_deg: float = 4.0  # the team: 4 deg fastened, plumb once the nut is off
    mass: float = c.MODULE_MASS
    com_up: float = c.MODULE_SIZE[1] / 2  # m above the bottom edge. GUESS
    com_side: float = 0.0  # m off the centre line. GUESS
    com_out: float = 0.0  # m in front of the pins when fastened. 0 = hangs plumb, as observed
    pin_h: float = 1.59  # m above the door's bottom edge: the notches. PHOTO: bracket 1.571-1.626
    pin_r: float = 0.004  # PHOTO
    notch: float = 0.006  # m, depth of the notch below its front lip. PHOTO: 3 to 10 mm
    mu: float = 0.3  # friction, all contacts. GUESS
    tube_len: float = c.TUBE_LENGTH
    tube_dz: float = 0.0
    beyond_deg: float = 3.0  # how far past plumb the bottom is pulled
    lift: float = 0.025  # m, the push up: notch depth + about 10 mm of sag; the tube allows 29
    jaw_up: float = 0.060  # m, jaw height above the ledge
    jaw_play: float = 0.0025  # m each side
    jaw_half: float = 0.05  # m, half the jaws' width along the module's bottom
    ledge: float = 0.015  # m under the edge, from each jaw. 0 = no ledge
    back_jaw: bool = True
    pads: bool = True  # ledge = two feet near its ends instead of a straight bar
    crank: float = 0.040  # m, gripper axis further from the door than the jaws (clears the ledge)
    err_x: float = 0.0  # m, aiming error out of the door when the jaws arrive
    err_z: float = 0.0  # m, aiming error upwards
    chamfer: float = 0.012  # m, sloped lead-in at the top of each jaw, this much wider at the mouth
    stuck: float = 0.0  # m, extra depth of ONE notch: that side stays hooked
    out: float = 0.14  # m, final pull away from the door
    k_tool: float = 8000.0  # N/m, arm + fingers. GUESS
    dt: float = 0.0005


BACK = 0.003  # m, the module's back stands this far off the plate
# cell_model squeezes the scan's depth to the taped 6.5 cm. But that was taped on a SIDE RIM, where
# the unsqueezed scan reads 64 to 66 mm (8.4 cm overall). Squeezed, the bottom edge is 51 mm; real 65.
SCAN_DEPTH = 0.0836  # m, overall front-to-back, as scanned
HALF = SCAN_DEPTH / 2
PLATFORM_BELOW = 0.020  # m, finger platform below the ledge
_parts = None


@contextmanager
def true_depth():
    """Build cell_model's module at its real depth, without editing cell_model."""
    old = c.MODULE_SIZE
    c.MODULE_SIZE = (old[0], old[1], SCAN_DEPTH)
    try:
        yield
    finally:
        c.MODULE_SIZE = old


def parts() -> list[np.ndarray]:
    global _parts
    if _parts is None:
        with true_depth():
            _parts = c.scan_parts()
    return _parts


def profile(height: float) -> tuple[float, float]:
    """Front-to-back extent of the module's lowest `height` metres, over the jaws' 10 cm width."""
    pts = np.vstack(parts()) + [BACK, 0, 0]
    m = (np.abs(pts[:, 1] + c.MODULE_FROM_HINGE) < 0.05) & (
        pts[:, 2] < c.DOOR_Z + c.MODULE_BOTTOM + height
    )
    return float(pts[m, 0].min()), float(pts[m, 0].max())


def build(p: P) -> mujoco.MjModel:
    bottom = c.DOOR_Z + c.MODULE_BOTTOM
    pin_z = c.DOOR_Z + p.pin_h
    pin_x = BACK + HALF  # mid-depth
    com = [pin_x + p.com_out, -(c.MODULE_FROM_HINGE + p.com_side), bottom + p.com_up]
    t, w, h = SCAN_DEPTH, c.MODULE_SIZE[0], c.MODULE_SIZE[1]
    inertia = [p.mass / 12 * (a * a + b * b) for a, b in ((w, h), (t, h), (t, w))]
    lean = np.radians(p.lean_deg)
    ends = [-(c.BRACKET[0] + 0.012), -(c.BRACKET[1] - 0.012)]  # notches, in from the bracket's ends
    spec = mujoco.MjSpec()
    spec.option.timestep = p.dt
    spec.option.gravity = [G * np.sin(lean), 0, -G * np.cos(lean)]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.compiler.inertiafromgeom = False
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    # contact groups: 1 body shell, 2 pins and notches, 4 tab and stud, 8 tool
    world = spec.worldbody

    def add(body, name, kind, size, pos, kind_bits, hits, quat=None):
        g = body.add_geom(name=name, type=kind, pos=pos)
        g.size = list(size) + [0] * (3 - len(size))
        g.contype, g.conaffinity = kind_bits, hits
        g.friction = [p.mu, 0.005, 0.0001]
        g.solref = [0.004, 1]
        g.solimp = [0.95, 0.99, 0.0005, 0.5, 2]
        if quat is not None:
            g.quat = quat
        return g

    def slab(body, name, lo, hi, kind_bits, hits):
        lo, hi = np.array(lo), np.array(hi)
        return add(body, name, box, (hi - lo) / 2, (hi + lo) / 2, kind_bits, hits)

    # door: plate, tube, ledges
    slab(world, "plate", (-0.03, -c.DOOR_W, c.DOOR_Z), (0, 0, c.DOOR_Z + c.DOOR_H), 0, 1)
    centre = np.array([p.tube_len / 2, -c.TUBE_FROM_HINGE, c.DOOR_Z + c.TUBE_H + p.tube_dz])
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        pos = centre + [0, c.TUBE_R * np.cos(a), c.TUBE_R * np.sin(a)]
        pos[1:] -= np.array([np.cos(a), np.sin(a)]) * 0.002
        add(
            world,
            f"tube{i}",
            box,
            (p.tube_len / 2, 0.002, c.TUBE_R * np.pi / 24),
            pos,
            0,
            1,
            quat=[np.cos(a / 2), np.sin(a / 2), 0, 0],
        )
    for i, (h0, h1) in enumerate(c.LEDGES):
        slab(
            world,
            f"ledge{i}",
            (0, -0.575, c.DOOR_Z + h0),
            (c.LEDGE_DEPTH, -0.022, c.DOOR_Z + h1),
            0,
            1 | 8,
        )
    # notches: floor, back wall towards the plate, front lip
    floor = pin_z - p.pin_r
    gap = p.pin_r + 0.0006
    for i, y in enumerate(ends):
        slab(
            world,
            f"floor{i}",
            (0, y - 0.002, floor - 0.01),
            (pin_x + gap + 0.005, y + 0.002, floor),
            0,
            2,
        )
        slab(
            world,
            f"back{i}",
            (pin_x - gap - 0.006, y - 0.002, floor),
            (pin_x - gap, y + 0.002, floor + p.notch + 0.008),
            0,
            2,
        )
        slab(
            world,
            f"lip{i}",
            (pin_x + gap, y - 0.002, floor),
            (pin_x + gap + 0.005, y + 0.002, floor + p.notch),
            0,
            2,
        )
        if i == 1 and p.stuck:  # walls and a roof: this pin cannot get out
            x0, x1 = pin_x - gap - 0.006, pin_x + gap + 0.005
            slab(
                world,
                "lip_stuck",
                (pin_x + gap, y - 0.002, floor),
                (x1, y + 0.002, floor + p.stuck),
                0,
                2,
            )
            slab(
                world,
                "back_stuck",
                (x0, y - 0.002, floor),
                (pin_x - gap, y + 0.002, floor + p.stuck),
                0,
                2,
            )
            roof = floor + 2 * p.pin_r + 0.001
            slab(world, "lip_roof", (x0, y - 0.002, roof), (x1, y + 0.002, roof + 0.005), 0, 2)
    # stud through the lower tab
    stud = np.array([c.STUD_TIP / 2, -c.STUD_FROM_HINGE, c.DOOR_Z + c.STUD_H])
    add(world, "stud", cyl, (0.003, c.STUD_TIP / 2), stud, 0, 4, quat=[0.7071068, 0, 0.7071068, 0])

    module = world.add_body(name="module")
    module.add_freejoint(name="free")
    module.explicitinertial = True
    module.mass, module.ipos, module.inertia = p.mass, com, inertia
    for i, points in enumerate(parts()):
        spec.add_mesh(name=f"m{i}", uservert=(points + [BACK, 0, 0]).ravel().tolist())
        g = module.add_geom(name=f"shell{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}")
        g.contype, g.conaffinity = 1, 8
        g.friction = [p.mu, 0.005, 0.0001]
        g.solref = [0.004, 1]
    along_y = [0.7071068, 0.7071068, 0, 0]
    for i, y in enumerate(ends):
        add(module, f"pin{i}", cyl, (p.pin_r, 0.008), [pin_x, y, pin_z], 2, 0, quat=along_y)
    hole, outer, x0, x1 = 0.0035, 0.011, c.NUT_SEAT - 0.004, c.NUT_SEAT
    sy, sz = stud[1], stud[2]
    for name, lo, hi in (
        ("top", (sy - outer, sz + hole), (sy + outer, sz + outer)),
        ("low", (sy - outer, sz - outer), (sy + outer, sz - hole)),
        ("l", (sy - outer, sz - hole), (sy - hole, sz + hole)),
        ("r", (sy + hole, sz - hole), (sy + outer, sz + hole)),
    ):
        slab(module, f"tab_{name}", (x0, *lo), (x1, *hi), 4, 0)

    nut = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="nut")
    nut.objtype, nut.name1, nut.name2 = mujoco.mjtObj.mjOBJ_BODY, "module", "world"
    nut.solref = [0.004, 1]

    # tool: origin = finger platform; ledge top PLATFORM_BELOW above it, jaws rise from there
    park = [pin_x, -c.MODULE_FROM_HINGE, bottom - 0.25]
    tool = world.add_body(name="tool", pos=park, gravcomp=1)
    tool.explicitinertial = True
    tool.mass, tool.ipos, tool.inertia = 0.5, [0, 0, 0.03], [0.002, 0.002, 0.002]
    for name, axis, kind, damping in (
        ("tx", [1, 0, 0], mujoco.mjtJoint.mjJNT_SLIDE, 130),
        ("tz", [0, 0, 1], mujoco.mjtJoint.mjJNT_SLIDE, 130),
        ("ty", [0, 1, 0], mujoco.mjtJoint.mjJNT_HINGE, 4),
    ):
        tool.add_joint(name=name, type=kind, axis=axis, damping=damping)
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=p.k_tool if kind == mujoco.mjtJoint.mjJNT_SLIDE else 500.0)
    top = PLATFORM_BELOW
    # the bottom edge is rounded: fit the jaws to its profile in the scan, not to the 65 mm body
    near_x, far_x = profile(p.jaw_up)
    mid = (near_x + far_x) / 2 - pin_x - p.crank  # tool x is measured from the gripper axis
    face = (far_x - near_x) / 2 + p.jaw_play
    for side, on in ((1, True), (-1, p.back_jaw)):
        if not on:
            continue
        x_in, x_out = mid + side * face, mid + side * (face + 0.006)
        slab(
            tool,
            f"jaw{side}",
            (min(x_in, x_out), -p.jaw_half, top - 0.008),
            (max(x_in, x_out), p.jaw_half, top + p.jaw_up),
            8,
            1,
        )
        if p.chamfer:  # a 45 degree flare above the jaw: it pushes the hanging module into place
            half_len = p.chamfer / np.sqrt(2)
            x0 = mid + side * (face + p.chamfer / 2 + 0.0015)
            add(
                tool,
                f"jawlead{side}",
                box,
                (0.0015, p.jaw_half, half_len),
                [x0, 0, top + p.jaw_up + p.chamfer / 2],
                8,
                1,
                quat=[np.cos(side * np.pi / 8), 0, np.sin(side * np.pi / 8), 0],
            )
        if p.ledge:
            a, b = mid + side * face, mid + side * (face - p.ledge)
            lo, hi = min(a, b), max(a, b)
            if p.pads:  # two feet near the ends, standing proud: contact there, whatever the edge
                for end in (-1, 1):
                    y0, y1 = sorted((end * p.jaw_half, end * (p.jaw_half - 0.016)))
                    slab(tool, f"toe{side}{end}", (lo, y0, top - 0.008), (hi, y1, top), 8, 1)
                slab(
                    tool,
                    f"jawbar{side}",
                    (lo, -p.jaw_half, top - 0.008),
                    (hi, p.jaw_half, top - 0.002),
                    8,
                    1,
                )
            else:
                slab(
                    tool, f"toe{side}", (lo, -p.jaw_half, top - 0.008), (hi, p.jaw_half, top), 8, 1
                )
    return spec.compile()


class Run:
    """One removal. Phases advance on the simulated state; `log` collects what happened."""

    def __init__(self, p: P):
        self.p = p
        self.m = build(p)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.body = self.m.body("module").id
        self.pin = np.array([BACK + HALF, c.DOOR_Z + p.pin_h])
        self.bottom = np.array([BACK + HALF, c.DOOR_Z + c.MODULE_BOTTOM])
        self.park = self.m.body("tool").pos.copy()
        self.names = [self.m.geom(i).name for i in range(self.m.ngeom)]
        self.each_step = None  # the window hooks in here
        self.trace: list[str] = []
        self.peak = {
            "finger": 0.0,
            "moment": 0.0,
            "tube": 0.0,
            "plate": 0.0,
            "jaw": 0.0,
            "penetration": 0.0,
        }

    # --- state read from the simulation

    def angle(self) -> float:
        """Rotation about the door-width axis; + = bottom out of the door (deg)."""
        up = self.d.xmat[self.body].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arctan2(-up[0], up[2])))

    def world(self, point) -> np.ndarray:
        """A module point given where it is when fastened (door frame)."""
        return self.d.xpos[self.body] + self.d.xmat[self.body].reshape(3, 3) @ np.asarray(point)

    def snapshot(self, phase: str) -> None:
        """What the module is doing at the end of a phase."""
        rot = self.d.xmat[self.body].reshape(3, 3)
        floor = self.pin[1] - self.p.pin_r
        pins = [(self.d.geom(f"pin{i}").xpos[2] - self.p.pin_r - floor) * 1000 for i in range(2)]
        self.trace.append(
            f"{phase:9s} pitch {self.angle():+6.1f}  roll {np.degrees(np.arcsin(rot[2, 1])):+5.1f} deg  "
            f"pins up {pins[0]:+6.1f} {pins[1]:+6.1f} mm  jaw {self.forces()['jaw']:6.1f} N  M {self.moment():+5.1f} Nm"
        )

    def finger_moments(self) -> dict:
        """
        Moment of everything touching each finger (jaw, flare, feet), about its platform (Nm):
        weight on the feet, squeeze at its height and any sideways moment together.
        """
        origin = self.d.body("tool").xpos
        along = self.d.body("tool").xmat.reshape(3, 3)[:, 0]
        # each platform sits 25 mm to its side of the gripper's axis (as in scripts/fingers.py)
        at = {side: origin + side * 0.025 * along for side in (1, -1)}
        total = {1: np.zeros(3), -1: np.zeros(3)}
        f = np.zeros(6)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            a, b = self.names[con.geom1], self.names[con.geom2]
            tool_first = a.startswith(("jaw", "toe"))
            name = a if tool_first else b
            if not name.startswith(("jaw", "toe")):
                continue
            side = -1 if name.lstrip("abdejlortw_").startswith("-1") else 1
            mujoco.mj_contactForce(self.m, self.d, i, f)
            force = con.frame.reshape(3, 3).T @ f[:3]  # on geom2
            if tool_first:
                force = -force
            total[side] += np.cross(con.pos - at[side], force)
        return {k: float(np.linalg.norm(v)) for k, v in total.items()}

    def camera(self, point) -> np.ndarray:
        """
        Where a module point (fastened coordinates) appears in the wrist camera, in pixels from
        the centre. The camera looks along the tool, CAMERA_OFFSET towards the robot side.
        """
        platform_to_flange = c.FINGERTIP - (c.BODY - c.PLATFORM)
        angle = -float(self.d.joint("ty").qpos[0])
        up = np.array([-np.sin(angle), 0.0, np.cos(angle)])
        side = np.array([np.cos(angle), 0.0, np.sin(angle)])
        origin = self.d.body("tool").xpos
        eye = origin - up * (platform_to_flange - c.CAMERA_Z) + side * c.CAMERA_OFFSET
        rel = self.world(point) - eye
        focal = 360 / np.tan(np.radians(c.CAMERA_FOVY) / 2)  # px at 1280 x 720
        along = rel @ up
        return focal * np.array([rel[1] / along, (rel @ side) / along])

    def top_corners(self) -> np.ndarray:
        """Both top front corners of the module, in camera pixels."""
        top = c.DOOR_Z + c.MODULE_BOTTOM + c.MODULE_SIZE[1]
        half = c.MODULE_SIZE[0] / 2
        front = BACK + SCAN_DEPTH
        return np.array(
            [self.camera([front, -(c.MODULE_FROM_HINGE + d * half), top]) for d in (-1, 1)]
        )

    def pins_up(self) -> float:
        """How far the lower pin has risen above the notch floor (m)."""
        floor = self.pin[1] - self.p.pin_r
        zs = [self.d.geom(f"pin{i}").xpos[2] - self.p.pin_r for i in range(2)]
        return float(min(zs) - floor)

    def forces(self) -> dict:
        out = {
            "tube": 0.0,
            "plate": 0.0,
            "jaw": 0.0,
            "ledge": 0.0,
            "notch": np.zeros(3),
            "penetration": 0.0,
        }
        f = np.zeros(6)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            a, b = self.names[con.geom1], self.names[con.geom2]
            mujoco.mj_contactForce(self.m, self.d, i, f)
            other = a if b.startswith(("shell", "pin", "tab")) else b
            out["penetration"] = max(out["penetration"], -con.dist)
            if other.startswith(("floor", "back", "lip")):
                world = con.frame.reshape(3, 3).T @ f[:3]
                out["notch"] += world if b.startswith("pin") else -world
            if other.startswith(("toe", "jawbar")):
                out["ledge"] += float(abs(f[0]))
            elif other.startswith("jaw"):
                out["jaw"] += float(abs(f[0]))
            for key in ("tube", "plate"):
                if other.startswith(key):
                    out[key] += float(abs(f[0]))
        return out

    # --- the tool

    def target(self, platform_xz, angle_deg) -> None:
        self.d.ctrl[0] = platform_xz[0] - self.park[0]
        self.d.ctrl[1] = platform_xz[1] - self.park[2]
        self.d.ctrl[2] = -np.radians(angle_deg)

    def under(self, bottom_xz, angle_deg) -> np.ndarray:
        """Platform position that puts the ledge under the module's bottom, aligned with it."""
        a = np.radians(angle_deg)
        up = np.array([-np.sin(a), np.cos(a)])
        out = np.array([np.cos(a), np.sin(a)])
        return np.asarray(bottom_xz) - up * (PLATFORM_BELOW + 0.0008) + out * self.p.crank

    def ledge_point(self, platform_xz, angle_deg) -> np.ndarray:
        """The inverse of `under`."""
        return np.asarray(platform_xz) - self.under((0.0, 0.0), angle_deg)

    def step(self, seconds: float, plan=None, watch=True) -> None:
        n = max(1, int(seconds / self.p.dt))
        for i in range(n):
            if plan is not None:
                s = min((i + 1) / n / 0.8, 1.0)  # move in 80 % of the time, then settle
                s = s * s * (3 - 2 * s)
                self.target(*plan(s))
            mujoco.mj_step(self.m, self.d)
            if self.each_step is not None:
                self.each_step()
            if watch and i % 20 == 0:  # peaks
                f = self.forces()
                for key in ("tube", "plate", "jaw", "penetration"):
                    self.peak[key] = max(self.peak[key], f[key])
                self.peak["moment"] = max(self.peak["moment"], abs(self.moment()))
                self.peak["finger"] = max(self.peak["finger"], *self.finger_moments().values())

    def moment(self) -> float:
        """Pitch moment on the finger platform (Nm)."""
        return float(self.d.actuator("ty").force[0])

    def load(self) -> tuple[float, float]:
        """Force the tool is exerting, x and z (N)."""
        return float(self.d.actuator("tx").force[0]), float(self.d.actuator("tz").force[0])


def swing(p: P, hold: float = 0.5, seconds: float = 6.0) -> tuple[Run, dict]:
    """Fastened, then the nut comes off. No tool anywhere near."""
    run = Run(p)
    run.target((run.park[0], run.park[2]), 0)
    run.step(hold, watch=False)
    fastened = run.angle()
    run.d.eq_active[0] = 0
    times, angles = [], []
    for i in range(int(seconds / p.dt)):
        mujoco.mj_step(run.m, run.d)
        if i % 20 == 0:
            times.append(i * p.dt)
            angles.append(run.angle())
    a = np.array(angles)
    mid = a[-len(a) // 4 :].mean()
    up = [times[i] for i in range(1, len(a)) if a[i - 1] < mid <= a[i]]
    return run, {
        "fastened": fastened,
        "rest": float(mid),
        "first_peak": float(a.max()),
        "period": float(np.diff(up).mean()) if len(up) > 2 else float("nan"),
        "notch_force": run.forces()["notch"],
    }


def removal(p: P, run: Run | None = None) -> dict:
    """Jaws from below, pull past plumb, push up, bring upright, pull out."""
    if run is None:
        run, _ = swing(p, seconds=0.5)
        # wait for it to stop swinging, as the robot would. The extra damping only shortens the
        # wait (GUESS: cables, pin friction); it is removed again before the tool arrives.
        run.m.dof_damping[3:6] = 1.0
        run.step(8.0, watch=False)
        run.m.dof_damping[3:6] = 0.0
    rest = run.angle()
    speed = float(np.abs(run.d.qvel[3:6]).max())
    ledge_point = run.world([run.bottom[0], -c.MODULE_FROM_HINGE, run.bottom[1]])[[0, 2]]
    start = run.under(ledge_point, rest) + [p.err_x, p.err_z]
    low = start - [0, p.jaw_up + p.chamfer + 0.04]
    run.d.qpos[run.m.joint("tx").qposadr[0]] = low[0] - run.park[0]
    run.d.qpos[run.m.joint("tz").qposadr[0]] = low[1] - run.park[2]
    run.d.qpos[run.m.joint("ty").qposadr[0]] = -np.radians(rest)
    run.d.qvel[-3:] = 0
    run.target(low, rest)
    run.step(1.5, lambda s: (low + (start - low) * s, rest))
    run.snapshot("jaws in")
    inserted = {"moment": run.peak["moment"], "jaw": run.peak["jaw"]}

    r = ledge_point - run.pin
    final = rest + p.beyond_deg

    def arc(angle):
        a = np.radians(angle - rest)  # bottom outwards
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return run.under(run.pin + rot @ r, angle), angle

    run.step(2.0, lambda s: arc(rest + (final - rest) * s))
    pulled = {"angle": run.angle(), "pull_force": run.load()[0], "lift_force": run.load()[1]}
    run.snapshot("pulled")
    seen_before = run.top_corners()
    at, _ = arc(final)
    run.step(2.0, lambda s: (at + [0, p.lift * s], final))
    unhook_force = run.load()[1]
    pins = run.pins_up()
    run.snapshot("lifted")
    seen_after = run.top_corners()
    high = at + [0, p.lift]
    upright = p.lean_deg  # plumb under the tilted gravity
    # lean it back onto the front jaw (a little past plumb towards the robot side), then out
    lean_to = upright - 3.0

    def stand_up(s):  # turn about the ledge, so the module stays put on it
        angle = final + (lean_to - final) * s
        return run.under(run.ledge_point(high, final), angle), angle

    run.step(2.0, stand_up)
    run.snapshot("upright")
    over, angle = stand_up(1.0)
    run.step(3.0, lambda s: (over + [p.out * s, 0], angle))
    run.step(1.0)
    run.snapshot("out")

    near = np.vstack(parts()) + [BACK, 0, 0]
    r_hole = np.hypot(near[:, 1] + c.TUBE_FROM_HINGE, near[:, 2] - c.DOOR_Z - c.TUBE_H)
    near = near[r_hole < 0.125][::10]
    rot, pos = run.d.xmat[run.body].reshape(3, 3), run.d.xpos[run.body]
    out_by = float((near @ rot.T + pos)[:, 0].min() - p.tube_len)
    bottom_now = run.world([run.bottom[0], -c.MODULE_FROM_HINGE, run.bottom[1]])[[0, 2]]
    tool_now = np.array([run.d.body("tool").xpos[0], run.d.body("tool").xpos[2]])
    gap = float(np.linalg.norm(bottom_now - run.ledge_point(tool_now, angle)))
    result = {
        "rest_deg": rest,
        "still_rad_s": speed,
        "unhooked": pins > p.notch,
        "held": gap < 0.02 and abs(run.angle() - angle) < 12,
        "off_tube": out_by > 0,
        "pins_up_mm": pins * 1000,
        "angle_end": run.angle(),
        "tube_clear_mm": out_by * 1000,
        "pull_N": pulled["pull_force"],
        "support_N": pulled["lift_force"],
        "unhook_N": unhook_force,
        "carry_N": run.load()[1],
        "moment_Nm": run.peak["moment"],
        "finger_Nm": run.peak["finger"],
        "tube_N": run.peak["tube"],
        "plate_N": run.peak["plate"],
        "jaw_N": run.peak["jaw"],
        "jaw_hold_N": run.forces()["jaw"],
        "ledge_N": run.forces()["ledge"],
        "pen_mm": run.peak["penetration"] * 1000,
        "insert_Nm": inserted["moment"],
        "insert_N": inserted["jaw"],
    }
    result["image_shift_px"] = (seen_after - seen_before).round(1).tolist()
    result["corners_px"] = seen_after.round(0).tolist()
    rot = run.d.xmat[run.body].reshape(3, 3)
    result["roll_deg"] = float(np.degrees(np.arcsin(rot[2, 1])))
    result["trace"] = run.trace
    result["ok"] = result["unhooked"] and result["held"] and result["off_tube"]
    return result


# ------------------------------------------------------------------------------ reports


def nominal() -> None:
    p = P()
    print("=== 1. nut off, nothing touching it (gravity only)")
    run, s = swing(p)
    m, d_ = p.mass, c.DOOR_Z + p.pin_h - (c.DOOR_Z + c.MODULE_BOTTOM + p.com_up)
    inertia_pivot = p.mass / 12 * (SCAN_DEPTH**2 + c.MODULE_SIZE[1] ** 2) + m * d_**2
    period = 2 * np.pi * np.sqrt(inertia_pivot / (m * G * d_))
    print(
        f"  fastened {s['fastened']:.2f} deg -> comes to rest at {s['rest']:.2f} deg (observed: 4 deg, i.e. plumb)"
    )
    print(
        f"  overshoots to {s['first_peak']:.1f} deg, period {s['period']:.2f} s (pendulum formula {period:.2f} s)"
    )
    n = s["notch_force"]
    print(
        f"  notches carry x {n[0]:+.1f} N, z {n[2]:+.1f} N; weight is x {m * G * np.sin(np.radians(4)):+.1f}, z {-m * G * np.cos(np.radians(4)):+.1f}"
    )
    half = swing(replace(p, dt=p.dt / 2))[1]
    print(f"  half the timestep: rest {half['rest']:.2f} deg, period {half['period']:.2f} s")
    print("=== 2. force to hold the bottom past plumb (check this with a luggage scale)")
    height = p.pin_h - c.MODULE_BOTTOM
    for a in (3, 6, 10, 15):
        print(
            f"  {a:2d} deg: {m * G * d_ * np.tan(np.radians(a)) / height:.1f} N, bottom {height * np.sin(np.radians(a)) * 100:.1f} cm past plumb"
        )
    print("=== 3. the full removal with the jaws from below")
    r = removal(p)
    print("\n".join("  " + t for t in r.pop("trace")))
    for k, v in r.items():
        print(f"  {k:14s} {v:.2f}" if isinstance(v, float) else f"  {k:14s} {v}")


def line(name: str, r: dict) -> str:
    flags = "".join("y" if r[k] else "N" for k in ("unhooked", "held", "off_tube"))
    return (
        f"  {name:28s} {flags}  M {r['moment_Nm']:4.1f}  finger {r['finger_Nm']:4.1f} Nm  tube {r['tube_N']:5.1f} N  plate {r['plate_N']:5.1f} N"
        f"  squeeze {r['jaw_N']:5.1f} N  pins +{r['pins_up_mm']:4.1f} mm  end {r['angle_end']:+5.1f} deg"
    )


SWEEP = [
    ("nominal", {}),
    ("pull 0 deg past plumb", {"beyond_deg": 0.0}),
    ("pull 6 deg", {"beyond_deg": 6.0}),
    ("pull 10 deg", {"beyond_deg": 10.0}),
    ("pull 15 deg", {"beyond_deg": 15.0}),
    ("push up 8 mm", {"lift": 0.008}),
    ("push up 14 mm", {"lift": 0.014}),
    ("push up 26 mm", {"lift": 0.026}),
    ("push up 34 mm", {"lift": 0.034}),
    ("notch 3 mm", {"notch": 0.003}),
    ("notch 12 mm", {"notch": 0.012}),
    ("notches 2 cm lower", {"pin_h": 1.57}),
    ("notches 3 cm higher", {"pin_h": 1.62}),
    ("friction 0.15", {"mu": 0.15}),
    ("friction 0.6", {"mu": 0.6}),
    ("mass 6.5 kg", {"mass": 6.5}),
    ("CoM 8 cm lower", {"com_up": 0.22}),
    ("CoM 8 cm higher", {"com_up": 0.38}),
    ("CoM 15 mm to the side", {"com_side": 0.015}),
    ("CoM 25 mm to the side", {"com_side": 0.025}),
    ("CoM 35 mm to the side", {"com_side": 0.035}),
    ("CoM 35 mm other side", {"com_side": -0.035}),
    ("CoM 1 cm in front", {"com_out": 0.01}),
    ("CoM 1 cm behind", {"com_out": -0.01}),
    ("tube 8 cm", {"tube_len": 0.08}),
    ("tube 12 cm", {"tube_len": 0.12}),
    ("tube 8 mm lower", {"tube_dz": -0.008}),
    ("tube 4 mm higher", {"tube_dz": 0.004}),
    ("softer arm 3 kN/m", {"k_tool": 3000.0}),
    ("stiffer arm 20 kN/m", {"k_tool": 20000.0}),
]


def sweep() -> None:
    print(
        "flags: unhooked / still held / off the tube.  squeeze = peak force on the sides of the jaws"
    )
    for name, change in SWEEP:
        print(line(name, removal(replace(P(), **change))), flush=True)


def support() -> None:
    print("what must the tool have? flags: unhooked / still held / off the tube")
    for name, change in (
        ("ledge + front and back jaw", {}),
        ("ledge, front jaw only", {"back_jaw": False}),
        ("jaws, no ledge", {"ledge": 0.0}),
        ("jaws 3 cm tall", {"jaw_up": 0.03}),
        ("jaws 9 cm tall", {"jaw_up": 0.09}),
        ("play 1 mm", {"jaw_play": 0.001}),
        ("play 6 mm", {"jaw_play": 0.006}),
        ("straight ledge, centred", {"pads": False}),
        ("straight ledge, CoM +25 mm", {"pads": False, "com_side": 0.025}),
        ("feet, CoM +25 mm", {"com_side": 0.025}),
        ("feet, CoM -25 mm", {"com_side": -0.025}),
        ("feet, CoM +35 mm", {"com_side": 0.035}),
        ("feet, CoM -35 mm", {"com_side": -0.035}),
        ("feet 14 cm apart, +35 mm", {"jaw_half": 0.08, "com_side": 0.035}),
        ("feet 14 cm apart, -35 mm", {"jaw_half": 0.08, "com_side": -0.035}),
    ):
        print(line(name, removal(replace(P(), **change))), flush=True)


def aim() -> None:
    print("how much aiming error can the jaws take?  flags: unhooked / held / off the tube")
    for chamfer in (0.0, 0.012):
        print(f" jaw mouths flared by {chamfer * 1000:.0f} mm")
        for name, change in (
            *((f"out/in {d:+d} mm", {"err_x": d / 1000}) for d in (-12, -8, -4, 4, 8, 12)),
            *((f"up/down {d:+d} mm", {"err_z": d / 1000}) for d in (-8, -4, 4, 8)),
        ):
            print(line(name, removal(replace(P(), chamfer=chamfer, **change))), flush=True)


def reach(p: P = P(), crank: float | None = None) -> None:
    """
    Can the UR20 take that path from below, in cell_model, without touching the cabinet?
    The cabinet leans towards the lock edge here (what the team's observation implies). The
    module is not an obstacle; of the tool only the gripper and camera are modelled. `crank`:
    custom fingers bent so the gripper sits this much further from the door than the jaws.
    """
    if crank is None:
        for value in (0.0, 0.02, 0.03, 0.045):
            reach(p, value)
        return
    from team_solution.geometry import ik, matrix_to_posture

    lean = {"tilt_back_deg": 0.0, "tilt_side_deg": p.lean_deg}
    with true_depth():
        model, data = c.build(cfg=lean)
    cfg = dict(c.settings(), **lean)
    c.pose(model, data, c.HOME, cfg["door_open"])
    for i in range(model.ngeom):
        if model.geom(i).name.startswith("env_module"):
            model.geom_contype[i] = model.geom_conaffinity[i] = 0
    heading = np.radians(cfg["machine_yaw"] - 90 - cfg["door_open"])
    platform_to_flange = c.FINGERTIP - (c.BODY - c.PLATFORM)

    def world(depth, height):
        return c.to_world(c.door_point(c.MODULE_FROM_HINGE, height, depth + crank), cfg, heading)

    up = world(0, 1.5) - world(0, 0.5)
    up /= np.linalg.norm(up)
    normal = world(1.0, 1.0) - world(0.0, 1.0)
    normal /= np.linalg.norm(normal)
    height = p.pin_h - c.MODULE_BOTTOM

    def depth_at(angle_deg):  # where the bottom edge is, from the plate
        return BACK + HALF + height * np.sin(np.radians(angle_deg))

    low = c.MODULE_BOTTOM - 0.021
    rest, final = depth_at(p.lean_deg), depth_at(p.lean_deg + p.beyond_deg)
    legs = {
        "below": [world(rest, low - d) for d in np.linspace(0.075, 0.0, 12)],
        "pull": [world(d, low) for d in np.linspace(rest, final, 6)],
        "lift": [world(final, low + h) for h in np.linspace(0, p.lift, 6)],
        "out": [world(d, low + p.lift) for d in np.linspace(final, final + p.out, 12)],
    }
    path = [point for leg in legs.values() for point in leg]
    names = [name for name, leg in legs.items() for _ in leg]
    rng = np.random.default_rng(0)
    best = (-1, "", [])
    for attempt in range(60):
        x_axis = normal if attempt % 2 else -normal  # which jaw side the camera is on
        x_axis = x_axis - up * (x_axis @ up)
        x_axis /= np.linalg.norm(x_axis)
        rot = np.column_stack([x_axis, np.cross(up, x_axis), up])
        seed = np.array(c.HOME) if attempt < 2 else rng.uniform(-np.pi, np.pi, 6)
        why, qs = "", []
        for i, point in enumerate(path):
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = rot, point
            q = ik(matrix_to_posture(t), seed, [0, 0, platform_to_flange, 0, 0, 0], iterations=100)
            if q is None:
                why = "no IK"
                break
            q = np.array(q)
            if i and np.abs(q - seed).max() > 0.5:
                why = "joint jump"
                break
            if abs(q[5]) > np.radians(c.CABLE_WRIST3):
                why = "camera cable limit"
                break
            c.pose(model, data, q, grip=0.063)
            hits = c.touching(model, data)
            if hits:
                why = "hits " + ", ".join(sorted(hits))
                break
            seed = q
            qs.append(q)
        if len(qs) > best[0]:
            where = f"{why} during '{names[len(qs)]}'" if len(qs) < len(path) else ""
            best = (len(qs), where, qs)
        if len(qs) == len(path):
            break
    done, why, qs = best
    verdict = "CLEAR" if done == len(path) else f"{done}/{len(path)}, {why}"
    extra = c.MODULE_MASS * G * crank
    print(
        f"gripper offset {crank * 1000:2.0f} mm (adds {extra:.1f} Nm at the fingers), cabinet leaning {p.lean_deg:.0f} deg to the lock side: {verdict}"
    )
    if done == len(path):
        q = np.degrees(np.array(qs))
        print("  joints at the start (deg):", q[0].round(1).tolist())
        print("  joints at the end (deg):  ", q[-1].round(1).tolist())
        print("  largest joint travel over the path (deg):", np.ptp(q, axis=0).max().round(1))
    flange_z = min(w[2] for w in path) - platform_to_flange
    print(f"  lowest flange height {flange_z:.2f} m in the base frame (server box: >= 0.05)")


def view(p: P = P(), slow: float = 1.0) -> None:
    """
    The same physics, live in a window: nothing is replayed. Drag to turn, scroll to zoom,
    space pauses, close the window to quit. It starts again after each removal.
    The arm is not in this model: only the door's parts, the module and the two jaws.
    """
    import time

    import mujoco.viewer

    class WindowClosedError(Exception):
        pass

    paused = False

    def key(code: int) -> None:
        nonlocal paused
        if code == 32:
            paused = not paused

    colours = {
        "shell": (0.25, 0.75, 0.45, 0.45), "pin": (1.0, 0.2, 0.2, 1), "tab": (0.9, 0.9, 0.2, 1),
        "floor": (0.75, 0.75, 0.8, 1), "back": (0.75, 0.75, 0.8, 1), "lip": (0.75, 0.75, 0.8, 1),
        "jaw": (1.0, 0.55, 0.1, 1), "toe": (1.0, 0.55, 0.1, 1), "plate": (0.25, 0.27, 0.32, 1),
        "tube": (0.15, 0.15, 0.17, 1), "ledge": (0.35, 0.37, 0.42, 1), "stud": (0.9, 0.9, 0.95, 1),
    }  # fmt: skip
    first = Run(p)
    model, data = first.m, first.d
    for i in range(model.ngeom):
        for prefix, rgba in colours.items():
            if model.geom(i).name.startswith(prefix):
                model.geom_rgba[i] = rgba

    with mujoco.viewer.launch_passive(
        model, data, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as window:
        window.cam.lookat[:] = [0.08, -c.MODULE_FROM_HINGE, c.DOOR_Z + 1.32]
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.7, 60, -8
        window.opt.label = mujoco.mjtLabel.mjLABEL_NONE
        clock = [time.time(), 0.0, ""]

        def show() -> None:
            clock[1] += p.dt
            if clock[1] < 1 / 60:
                return
            clock[1] = 0.0
            while paused and window.is_running():
                time.sleep(0.05)
                clock[0] = time.time()
            if not window.is_running():
                raise WindowClosedError
            window.sync()
            clock[0] += slow / 60
            time.sleep(max(0.0, clock[0] - time.time()))
            clock[0] = max(clock[0], time.time() - 0.1)

        def say(text: str) -> None:
            print(text, flush=True)

        try:
            while window.is_running():
                mujoco.mj_resetData(model, data)
                mujoco.mj_forward(model, data)
                run = first
                run.trace.clear()
                run.peak = dict.fromkeys(run.peak, 0.0)
                run.each_step = show
                clock[0] = time.time()
                say("fastened: the nut holds it at the door")
                run.target((run.park[0], run.park[2]), 0)
                run.step(2.0, watch=False)
                say("nut off: gravity swings it")
                run.d.eq_active[0] = 0
                run.step(4.0, watch=False)
                run.m.dof_damping[3:6] = 1.0  # the robot would wait for it to stop
                run.step(4.0, watch=False)
                run.m.dof_damping[3:6] = 0.0
                say("jaws up from below, pull, push up, turn upright, draw out")
                result = removal(p, run)
                for line_ in result["trace"]:
                    say("  " + line_)
                say(
                    f"removed: {result['ok']}, {result['finger_Nm']:.1f} Nm on a finger (limit 5)\n"
                )
                run.step(3.0, watch=False)
        except WindowClosedError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = {"nominal": nominal, "sweep": sweep, "support": support, "reach": reach, "aim": aim}
    tasks["view"] = view
    parser.add_argument("what", nargs="?", default="nominal", choices=list(tasks))
    tasks[parser.parse_args().what]()
