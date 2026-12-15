"""
The team's parts that ``team_green_mujoco_sim`` (the cell model of 14.12., ``cell_model.py``)
has and ``world.build`` didn't, ported to our frames, and the rules of the nut and module jobs:

- **On the door's inner side** (``door_inner``): the sensor module (the team's scan,
  ``models/door_module/module_scan.stl``, stretched to the taped size, leaning 4 deg top out) on
  its tube, the holder above it with its two hinge knuckles, the two cross bars (ledges) below
  it, the stud with its M6 nut, and the lock's cam behind the T-handle. The module is its own
  body (7.5 kg): welded to the door by the nut ("nut_on"), held at its top edge by two pivots
  ("holder0/1": the holder's shape is unknown, as in the reference).
- **On the arm** (``changer``, ``arm_tools``): the quick changer (blue) and the neck under the
  2FG7's body; as looks only (no contacts, no mass), the module fork (01-007 tool_SA, yellow)
  and the nut runner (the 2FG7 holds its clamp bar).
- **On the robot's table** (``table_tools``): the printed screw remover (it takes the nut off: a
  blue T-block with a hex socket, the 2FG7 takes it by its stem) and a spare fork standing on
  its arm tips, as free bodies where the reference sim has them.
- **The rules** (``TeamTools``, stepped by the server), as ideal as the reference's: the screw
  remover held while the fingers close on its stem; its socket on the nut undoes it
  (``SR_RATE``, 8 turns, the nut riding out 1 mm a turn); the fork clips on when the flange is
  lowered into its ring and off when it's put back down on its feet; the module held by the
  fork once its hooks are in the hole (the nut off), let go when it lies on the table; the
  holder lets go once the module's bottom has swung out 22.5 deg.

Numbers and where they come from: ``team_solution.door_module`` (shared with the task) and
``cell_model.py`` (TAPE, PHOTO, SHEET, GUESS). The door's parts collide with the arm (not with
the cabinet: the door's body is excluded from the world's) and have no mass.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from team_solution import door_module as dm

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "models/door_module/module_scan.stl"  # the team's scan of the sensor module (m)
TOOLS = ROOT / "models/arm_tools"  # fork_tool_SA.stl (mm), nut_runner_*.stl (mm)

MODULE_RGBA = [0.2, 0.6, 0.35, 1]
STUD_CLEAR = 0.018  # GUESS: the scan is cut back to the nut's seat this far round the stud
BRACKET = (0.055, 0.432, 1.571, 1.626)  # PHOTO: the holder above (from hinge a..b, height a..b)
BRACKET_DEPTH = 0.008  # GUESS
LEDGES = ((0.882, 0.949), (0.620, 0.660))  # PHOTO: cross bars below the module (heights)
LEDGE_SPAN, LEDGE_DEPTH = (0.022, 0.575), 0.035  # PHOTO, GUESS
LOCK_H = 1.01  # TAPE: the T-handle's axis; its cam behind it on the inner side
CAM_SPAN, CAM_DEPTH = (0.55, 0.59), 0.03  # PHOTO, GUESS
# collision bits: the module (4) meets the arm, the table and the floor (1), not the cabinet's
# hull (2: the shut door's module is inside it) or the door (excluded)
MODULE_BITS = (4, 5)
MACHINE_BITS = (2, 3)
STOP_BITS = (4, 0)  # the plate's stop behind the module: the module only
MODULE_DAMPING = 2.0  # GUESS: its swing on the holder dies down (the ring on the tube rubs)

# --- the arm: along the flange's z (SHEET; cell_model)
ADAPTER, QUICK_CHANGER, NECK = 0.0024, 0.0136, 0.054  # flange -> adapter -> changer -> neck
FORK_ORIGIN = (391.8, 1987.05, 7.85)  # CAD mm: the ring's back face on its axis
NUT_CLAMP_AT = 0.140  # GUESS: flange -> the nut runner's clamp bar, 20 mm inside the fingertips
NUT_ORIGIN = (-6.0, 68.0, 25.0)  # CAD mm: the clamp bar's middle
TOOL_ROT = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])  # the CAD's x along the flange's z
ARM_TOOLS = ("fork", "nut_runner")
NUT_PARTS = ("housing", "lid", "bearing_carrier", "coupling", "electronics_tray", "motor_straps",
             "clamp_u", "clamp_bar")  # fmt: skip

# --- the rules' tolerances (GUESS: the ideal grips' catch)
SOCKET_ON = (0.004, 0.002, 5.0)  # the socket on the nut: along (m), across (m), tilt (deg)
SOCKET_FLOAT = 0.003  # GUESS: m the socket is sprung back on the nut before the nut waits for it
CLIP_ON = (0.006, 4.0)  # the fork clips on: the flange this near its frame (m, deg)
CLIP_AWAY = 0.05  # m: after it unclips, the flange this far from it before it can clip on again
HOOK_IN = (0.010, 6.0)  # the hooks catch: this near their place in the hole (m, deg)
FORK_LIFTED = 0.02  # m: its feet this far off the table = picked up (so it can be put back)
FORK_DOWN = 0.005  # m: back on its feet within this: it unclips


def _triangles(path: Path) -> np.ndarray:
    import trimesh

    m = trimesh.load(path, force="mesh")
    return np.asarray(m.vertices)[np.asarray(m.faces)]


def _surface_points(v: np.ndarray, count: int = 150_000) -> np.ndarray:
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(v), count, p=area / area.sum())
    a, b = rng.random((2, len(pick), 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    t = v[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])


def _module_mesh():
    """The scan stretched to ``MODULE_SIZE`` (cell_model's frame, before it's hung): (triangles,
    the stretch's points -> cell_model's door frame)."""
    v = _triangles(SCAN)
    lo = v.reshape(-1, 3).min(0)
    v = (v - lo) * (np.array(dm.MODULE_SIZE) / (v.reshape(-1, 3).max(0) - lo))
    v[..., 0] -= dm.MODULE_SIZE[0] / 2
    top = dm.MODULE_BOTTOM + dm.MODULE_SIZE[1]

    def place(s):  # scan: x towards the free edge, y down from its top, z out of the door
        return np.stack([s[..., 2], -(dm.MODULE_FROM_HINGE + s[..., 0]),
                         dm.DOOR_Z + top - s[..., 1]], axis=-1)  # fmt: skip

    return v, place


def module_parts(cell: float = 0.035) -> tuple[np.ndarray, list[np.ndarray]]:
    """The module in our door frame: its triangles (n, 3, 3) to look at, and the convex pieces
    (point sets) it collides as: one hull would fill its ring's hole."""
    v, place = _module_mesh()
    tri = dm.ours(dm.hang(place(v)).reshape(-1, 3)).reshape(-1, 3, 3)
    p = place(_surface_points(v))
    stud = dm.point(dm.STUD_FROM_HINGE, dm.STUD_H)
    near = np.hypot(p[:, 1] - stud[1], p[:, 2] - stud[2]) < STUD_CLEAR
    p[near, 0] = np.minimum(p[near, 0], dm.NUT_SEAT)  # the nut's tab: nothing in front of the seat
    quadrant = np.floor(np.arctan2(p[:, 2] - stud[2], p[:, 1] - stud[1]) / (np.pi / 2))
    keys = np.column_stack([np.floor(p[:, 1:] / cell), near, quadrant]).astype(int)
    _, label = np.unique(keys, axis=0, return_inverse=True)
    parts = []
    for i in range(label.max() + 1):
        q = p[label.ravel() == i]
        if len(q) < 20 or np.linalg.svd(q - q.mean(0), compute_uv=False)[-1] < 0.004:
            continue  # slivers: qhull can't make a solid of them
        parts.append(dm.ours(dm.hang(q)))
    return tri, parts


def _hexagon(flats: float, z0: float, z1: float) -> np.ndarray:
    """A hex prism's corners along z."""
    r = flats / np.sqrt(3)
    a = np.radians(range(0, 360, 60))
    return np.array([[r * np.cos(t), r * np.sin(t), z] for z in (z0, z1) for t in a])


def door_inner(spec, door, offset) -> None:
    """The parts on the door's inner side (see the module's doc): on body ``door``, whose frame
    is the door frame moved by ``-offset`` (``world.build``'s hinge shift), and the module, a free
    body in the world placed on the door (its frame the door's)."""
    g_ = mujoco.mjtGeom
    box, cyl, mesh = g_.mjGEOM_BOX, g_.mjGEOM_CYLINDER, g_.mjGEOM_MESH
    off = np.asarray(offset, float)
    steel, black, shell = [0.7, 0.72, 0.75, 1], [0.08, 0.08, 0.09, 1], [0.15, 0.16, 0.19, 1]

    def slab(name, w, h, depth, rgba, solid=True):
        """from hinge w[0]..w[1], height h[0]..h[1], depth 0..``depth`` into the cabinet."""
        lo = np.array([w[0], dm.DOOR_Z + h[0], -depth])
        hi = np.array([w[1], dm.DOOR_Z + h[1], 0.0])
        g = door.add_geom(name=name, type=box, size=(hi - lo) / 2, pos=(hi + lo) / 2 - off,
                          rgba=rgba, mass=0)  # fmt: skip
        if not solid:
            g.contype = g.conaffinity = 0

    # the module: placed by build() on the door (world.place_module); free once the nut is off
    # at the shut door's pose (its frame the door's): the constraints' anchors are set from it
    module = spec.worldbody.add_body(name="module", pos=door.pos, quat=door.quat)
    module.add_freejoint(name="module_free").damping = [MODULE_DAMPING] * 3
    module.explicitinertial = True
    module.mass = dm.MODULE_MASS
    module.ipos = dm.module_com() - off
    w, h, t = dm.MODULE_SIZE
    m = dm.MODULE_MASS / 12
    module.inertia = [m * (h * h + t * t), m * (w * w + t * t), m * (w * w + h * h)]
    tri, parts = module_parts()
    spec.add_mesh(name="module", uservert=tri.reshape(-1).tolist(),
                  userface=list(range(len(tri) * 3)))  # fmt: skip
    g = module.add_geom(name="module", type=mesh, meshname="module", pos=-off, rgba=MODULE_RGBA,
                        mass=0)  # fmt: skip
    g.contype = g.conaffinity = 0
    for i, q in enumerate(parts):  # its collision: convex pieces, hidden (group 3)
        spec.add_mesh(name=f"module_c{i}", uservert=q.ravel().tolist())
        module.add_geom(name=f"module_c{i}", type=mesh, meshname=f"module_c{i}", pos=-off,
                        rgba=MODULE_RGBA, group=3, mass=0, contype=MODULE_BITS[0],
                        conaffinity=MODULE_BITS[1])  # fmt: skip
    eq = mujoco.mjtEq
    body = mujoco.mjtObj.mjOBJ_BODY
    weld = spec.add_equality(name="nut_on", type=eq.mjEQ_WELD, name1="module", name2="door",
                             objtype=body)  # fmt: skip
    weld.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]  # the module's frame on the door's
    for i, side in enumerate((-0.5, 0.5)):  # the holder: a pivot at each end of its top edge
        p = dm.top_hinge() + [side * dm.MODULE_SIZE[0], 0, 0] - off
        c = spec.add_equality(name=f"holder{i}", type=eq.mjEQ_CONNECT, name1="module",
                              name2="door", objtype=body)  # fmt: skip
        c.data[:6] = [*p, *p]
    spec.add_exclude(bodyname1="module", bodyname2="door")
    # the plate behind the module's lower part, which it rests against (the nut off, its bottom
    # can't swing in): a body on the door so that only the module meets it
    stop = door.add_body(name="module_stop")
    pts = np.vstack(parts)
    low = pts[pts[:, 1] < dm.DOOR_Z + dm.MODULE_BOTTOM + 0.15]
    back = float(low[:, 2].max())  # the module's back there (nearest the plate)
    lo = np.array([dm.MODULE_FROM_HINGE - 0.15, dm.DOOR_Z + dm.MODULE_BOTTOM - 0.02, back])
    hi = np.array([dm.MODULE_FROM_HINGE + 0.15, dm.DOOR_Z + dm.MODULE_BOTTOM + 0.15, back + 0.01])
    stop.add_geom(name="module_stop", type=box, size=(hi - lo) / 2, pos=(hi + lo) / 2 - off,
                  rgba=[0, 0, 0, 0], group=3, mass=0, contype=STOP_BITS[0],
                  conaffinity=STOP_BITS[1])  # fmt: skip

    # the tube the module's ring hangs on: a ring of thin boxes (a cylinder would fill it)
    c = dm.ours(dm.point(dm.TUBE_FROM_HINGE, dm.TUBE_H, dm.TUBE_LENGTH / 2))[0] - off
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 20, endpoint=False)):
        door.add_geom(name=f"tube{i}", type=box,
                      size=[0.002, dm.TUBE_R * np.pi / 20, dm.TUBE_LENGTH / 2],
                      pos=c + [dm.TUBE_R * np.cos(a), dm.TUBE_R * np.sin(a), 0],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], rgba=black, mass=0)  # fmt: skip
    w0, w1, h0, h1 = BRACKET
    slab("module_holder", (w0, w1), (h0, h1), BRACKET_DEPTH, steel)
    for i, side in enumerate((-0.5, 0.5)):  # the holder's knuckles at the module's top corners
        p = dm.top_hinge() + [side * (dm.MODULE_SIZE[0] - 0.05), 0, -0.006] - off
        g = door.add_geom(name=f"module_hinge{i}", type=cyl, size=[0.009, 0.022, 0], pos=p,
                          quat=[np.sqrt(0.5), 0, np.sqrt(0.5), 0], rgba=steel, mass=0)  # fmt: skip
        g.contype = g.conaffinity = 0
    for i, (h0, h1) in enumerate(LEDGES):
        slab(f"ledge{i}", LEDGE_SPAN, (h0, h1), LEDGE_DEPTH, shell)
    slab("lock_cam", CAM_SPAN, (LOCK_H - 0.03, LOCK_H + 0.03), CAM_DEPTH, steel)
    stud = dm.stud() - off
    door.add_geom(name="stud", type=cyl, size=[0.003, dm.STUD_TIP / 2, 0],
                  pos=stud - [0, 0, dm.STUD_TIP / 2], rgba=steel, mass=0)  # fmt: skip
    spec.add_mesh(name="nut", uservert=_hexagon(dm.NUT_FLATS, 0.0, -dm.NUT_HEIGHT).ravel().tolist())
    g = door.add_geom(name="nut", type=mesh, meshname="nut",
                      pos=dm.nut_inner() - off, rgba=[0.95, 0.95, 1, 1], mass=0)  # fmt: skip
    g.contype = g.conaffinity = 0
    # sites (a mesh geom's pos is its centre after the compile, not where it was put)
    door.add_site(name="nut_seat", pos=dm.nut_inner() - off, size=[0.002, 0, 0])
    module.add_site(name="module_hole", pos=dm.hole_centre() - off, size=[0.004, 0, 0])
    door.add_site(name="tube", pos=dm.ours(dm.point(dm.TUBE_FROM_HINGE, dm.TUBE_H))[0] - off,
                  size=[0.003, 0, 0])  # fmt: skip


def place_module(model, data) -> None:
    """The module on the door where it is (after the door's angle is set): its frame the door's."""
    if not mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "module") >= 0:
        return
    mujoco.mj_kinematics(model, data)
    a = model.joint("module_free").qposadr[0]
    data.qpos[a : a + 3] = data.body("door").xpos
    data.qpos[a + 3 : a + 7] = data.body("door").xquat


def changer(tool0) -> float:
    """The adapter, the quick changer (blue) and the neck on the flange, under the 2FG7's body;
    returns where the body starts (m from the flange)."""
    cyl = mujoco.mjtGeom.mjGEOM_CYLINDER
    silver = [0.85, 0.85, 0.87, 1]
    z = 0.0
    for name, r, length, rgba in (("adapter", 0.045, ADAPTER, silver),
                                  ("changer", 0.0355, QUICK_CHANGER, [0.2, 0.4, 0.8, 1]),
                                  ("neck", 0.0355, NECK, silver)):  # fmt: skip
        tool0.add_geom(name=name, type=cyl, size=[r, length / 2, 0], pos=[0, 0, z + length / 2],
                       rgba=rgba, mass=0)  # fmt: skip
        z += length
    return z


def _tool_mesh(spec, body, name, file, origin, at, rgba) -> None:
    v = _triangles(TOOLS / file).reshape(-1, 3)
    v = (v - origin) / 1000 @ TOOL_ROT.T + [0, 0, at]
    spec.add_mesh(name=name, uservert=v.ravel().tolist(), userface=list(range(len(v))))
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=rgba,
                      mass=0)  # fmt: skip
    g.contype = g.conaffinity = 0


def arm_tools(spec, tool0, tools=ARM_TOOLS) -> None:
    """The fork and/or the nut runner on the flange, as looks: no contacts, no mass (each is
    fetched from the table for its own job; neither is on the arm while the 2FG7 holds the
    knob: the fork's arms reach 8 cm past the fingertips, the nut runner 24 cm)."""
    unknown = set(tools) - set(ARM_TOOLS)
    if unknown:
        raise ValueError(f"arm tools {sorted(unknown)}: only {ARM_TOOLS}")
    if "fork" in tools:
        _tool_mesh(spec, tool0, "fork_tool", "fork_tool_SA.stl", FORK_ORIGIN, dm.FORK_BACK,
                   [0.95, 0.75, 0.2, 1])  # fmt: skip
    if "nut_runner" in tools:
        colours = {"housing": [0.25, 0.45, 0.8, 0.6], "lid": [0.25, 0.45, 0.8, 0.3]}
        for part in NUT_PARTS:
            _tool_mesh(spec, tool0, f"nut_tool_{part}", f"nut_runner_{part}.stl", NUT_ORIGIN,
                       NUT_CLAMP_AT, colours.get(part, [0.7, 0.7, 0.72, 1]))  # fmt: skip


def table_tools(spec) -> None:
    """The screw remover (body "screw_remover", site "sr_socket_tip", its frame ``dm.sr_stand``)
    and the spare fork (body "spare_fork", its frame the flange's when mounted) as free bodies on
    the robot table; the welds that hold them (and the module) on tool0, off."""
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    world = spec.worldbody
    w, d, h = dm.SR_BODY
    x0, x1, bar = dm.SR_BAR
    width, stem = dm.SR_STEM
    top, mid = h + stem + bar, (x0 + x1) / 2
    t = dm.sr_stand()
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, t[:3, :3].ravel())
    sr = world.add_body(name="screw_remover", pos=t[:3, 3], quat=q)
    sr.add_freejoint(name="screw_remover_free")
    blue = [0.1, 0.25, 0.85, 1]
    for name, lo, hi, mass in (("sr_body", (0, 0, 0), (w, d, h), 0.3),
                               ("sr_stem", (mid - width / 2, 0, h), (mid + width / 2, d, h + stem),
                                0.08),
                               ("sr_bar", (x0, 0, h + stem), (x1, d, top), 0.08)):  # fmt: skip
        lo, hi = np.array(lo), np.array(hi)
        sr.add_geom(name=name, type=box, size=(hi - lo) / 2, pos=(hi + lo) / 2, rgba=blue,
                    mass=mass)  # fmt: skip
    _, _, r, out = dm.SR_SOCKET
    tip = dm.sr_socket()
    along_y = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    for name, kind, size, pos, rgba in (
        ("sr_socket", cyl, [r, out / 2, 0], tip + [0, out / 2, 0], [0.05, 0.05, 0.05, 1]),
        ("sr_socket_mark", box, [0.002, 0.002, out / 2], tip + [r, out / 2, 0], [0.9, 0.2, 0.1, 1]),
    ):
        g = sr.add_geom(name=name, type=kind, size=size, pos=pos, quat=along_y, rgba=rgba,
                        mass=0.02 if name == "sr_socket" else 0)  # fmt: skip
        g.contype = g.conaffinity = 0
    nut = _hexagon(dm.NUT_FLATS, 0.0, dm.NUT_HEIGHT)
    spec.add_mesh(name="sr_nut", uservert=nut.ravel().tolist())
    g = sr.add_geom(name="sr_nut", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="sr_nut", pos=tip,
                    quat=[np.sqrt(0.5), -np.sqrt(0.5), 0, 0], rgba=[0.95, 0.95, 1, 0],
                    mass=0)  # fmt: skip  # the nut in the socket, shown once it's off
    g.contype = g.conaffinity = 0
    sr.add_site(name="sr_socket_tip", pos=tip, size=[0.003, 0, 0])

    t = dm.fork_stand()
    fork = world.add_body(name="spare_fork", pos=t[:3, 3], quat=[0, 1, 0, 0])  # z down
    fork.add_freejoint(name="spare_fork_free")
    _tool_mesh(spec, fork, "spare_fork", "fork_tool_SA.stl", FORK_ORIGIN, dm.FORK_BACK,
               [0.95, 0.75, 0.2, 1])  # fmt: skip
    fork.add_geom(name="spare_fork_feet", type=box, size=[0.10, 0.02, 0.006],  # what it stands on
                  pos=[0, 0, dm.FORK_TIPS - 0.006], rgba=[0, 0, 0, 0], mass=0.25)  # fmt: skip
    for other in ("door", "module", "module_stop"):  # the feet stand it up: not the arms' shape
        spec.add_exclude(bodyname1="spare_fork", bodyname2=other)

    eq, body = mujoco.mjtEq, mujoco.mjtObj.mjOBJ_BODY
    for name, held in (("hold_sr", "screw_remover"), ("hold_fork", "spare_fork"),
                       ("hold_module", "module")):  # fmt: skip
        spec.add_equality(name=name, type=eq.mjEQ_WELD, name1="tool0", name2=held, objtype=body,
                          active=False, solref=[0.005, 1.0])  # fmt: skip
        for near in ("tool0", "d455"):  # held: the weld is the grip, no contacts to fight it
            spec.add_exclude(bodyname1=near, bodyname2=held)


HELD = {"screw_remover": "hold_sr", "spare_fork": "hold_fork", "module": "hold_module"}


class TeamTools:
    """
    The rules of the nut and module jobs in the cell (``build(team_parts=True)``); ``step`` after
    every physics step, ``between_fingers`` / ``grip`` from the gripper. See the module's doc.
    """

    def __init__(self, model) -> None:
        self.model = model
        names = ("nut_on", "holder0", "holder1", "hold_sr", "hold_fork", "hold_module")
        self.eq = {n: model.equality(n).id for n in names}
        self.nut = model.geom("nut").id
        self.nut_pos0 = model.geom_pos[self.nut].copy()
        self.sr_nut = model.geom("sr_nut").id
        self.mark = model.geom("sr_socket_mark").id
        self.mark_pos0 = model.geom_pos[self.mark].copy()
        self.feet = model.geom("spare_fork_feet").id
        self.module_geoms = {i for i in range(model.ngeom)
                             if model.geom_bodyid[i] == model.body("module").id}  # fmt: skip
        self.table = {model.geom(n).id for n in ("table", "floor")}
        self.turns = 0.0
        self.on_nut, self.along_mm = False, None
        self.fork_lifted = False
        self.clip_armed = True
        self.swing_deg = 0.0

    # ------------------------------------------------------------- helpers

    def _active(self, d, name: str) -> bool:
        return bool(d.eq_active[self.eq[name]])

    def _hold(self, d, name: str, held: str, on: bool) -> None:
        """Weld ``held`` to tool0 where it is now (``on``), or let go."""
        e = self.eq[name]
        if on and not d.eq_active[e]:
            t, b = d.body("tool0"), d.body(held)
            r1 = t.xmat.reshape(3, 3)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (r1.T @ b.xmat.reshape(3, 3)).ravel())
            self.model.eq_data[e, :11] = [0, 0, 0, *(r1.T @ (b.xpos - t.xpos)), *q, 1]
        d.eq_active[e] = int(on)

    @staticmethod
    def _frame(d, body: str) -> tuple[np.ndarray, np.ndarray]:
        b = d.body(body)
        return b.xmat.reshape(3, 3), b.xpos

    # ------------------------------------------------------------- the gripper

    def between_fingers(self, d, tcp_site) -> tuple[float, float] | None:
        """The screw remover's stem between the fingers (so that they'd close on its sides): its
        width (mm) and its centre's offset along the closing x (mm); else None."""
        from mujoco_cell import world as w

        r_t = tcp_site.xmat.reshape(3, 3)
        r_s, p_s = self._frame(d, "screw_remover")
        x0, x1, _ = dm.SR_BAR
        width, stem = dm.SR_STEM
        centre = p_s + r_s @ [(x0 + x1) / 2, dm.SR_BODY[1] / 2, dm.SR_BODY[2] + stem / 2]
        rel = r_t.T @ (centre - tcp_site.xpos)
        across = abs(float(r_t[:, 0] @ r_s[:, 0]))
        back = rel[2] - dm.SR_BODY[1] / 2  # the stem's back face, along the tool
        pad = w.TWOFG_FINGER[2] - (w.TWOFG_TIP - w.TWOFG_TCP)
        ok = (across > np.cos(np.radians(10))
              and abs(rel[0]) < (w.TWOFG_OPEN - width) / 2 + 0.0005
              and abs(rel[1]) < (stem + w.TWOFG_FINGER[1]) / 2 - 0.004
              and back < w.TWOFG_TIP - w.TWOFG_TCP - 0.003
              and back > -pad)  # fmt: skip
        return (width * 1000, float(rel[0]) * 1000) if ok else None

    def grip(self, d, on: bool) -> None:
        """The fingers closed on the stem (``on``), or opened."""
        self._hold(d, "hold_sr", "screw_remover", on)

    # ------------------------------------------------------------- each step

    def step(self, d, dt: float) -> None:
        self._nut(d, dt)
        self._fork(d)
        self._module(d)

    def _nut(self, d, dt: float) -> None:
        """The socket on the nut undoes it, ``SR_RATE`` turns/s; it rides out ``NUT_PITCH`` a turn;
        after ``NUT_TURNS`` it's off (in the socket) and the module is free of the stud."""
        self.on_nut, self.along_mm = False, None
        if not self._active(d, "hold_sr") or not self._active(d, "nut_on"):
            return
        r_d, _ = self._frame(d, "door")
        out = -r_d[:, 2]  # out of the inner face, along the stud
        face = d.site("nut_seat").xpos + out * self.turns * dm.NUT_PITCH
        r_s, _ = self._frame(d, "screw_remover")
        tip = d.site("sr_socket_tip").xpos
        along = float((tip - face) @ out)
        across = np.linalg.norm((tip - face) - along * out)
        tilt = np.degrees(np.arccos(np.clip(-r_s[:, 1] @ -out, -1, 1)))
        along_ok, across_ok, tilt_ok = SOCKET_ON
        self.along_mm = 1000 * along  # + the socket's tip short of the nut's face
        self.on_nut = bool(abs(along) < along_ok and across < across_ok and tilt < tilt_ok)
        if not self.on_nut or along < -SOCKET_FLOAT:  # the socket pushed all in: the nut waits
            return
        self.turns = min(self.turns + dm.SR_RATE * dt, dm.NUT_TURNS)
        m = self.model
        m.geom_pos[self.nut] = self.nut_pos0 + [0, 0, -self.turns * dm.NUT_PITCH]
        a = 2 * np.pi * self.turns
        mujoco.mju_axisAngle2Quat(m.geom_quat[self.nut], np.array([0, 0, 1.0]), a)
        _, _, rad, length = dm.SR_SOCKET
        m.geom_pos[self.mark] = dm.sr_socket() + [rad * np.cos(a), length / 2, rad * np.sin(a)]
        if self.turns >= dm.NUT_TURNS:
            d.eq_active[self.eq["nut_on"]] = 0
            m.geom_rgba[self.nut, 3] = 0.0
            m.geom_rgba[self.sr_nut, 3] = 1.0

    def _fork(self, d) -> None:
        """The fork clips on when the flange is lowered into it (its frame on the flange's); once
        lifted off the table, it unclips when it's put back on its feet."""
        feet = d.geom("spare_fork_feet")
        bottom = feet.xpos[2] - self.model.geom_size[self.feet][2] - dm.TABLE_TOP
        if not self._active(d, "hold_fork"):
            r_t, p_t = self._frame(d, "tool0")
            r_f, p_f = self._frame(d, "spare_fork")
            dist, ang = np.linalg.norm(p_t - p_f), np.degrees(np.arccos(
                np.clip((np.trace(r_t.T @ r_f) - 1) / 2, -1, 1)))  # fmt: skip
            if dist > CLIP_AWAY:
                self.clip_armed = True  # the flange away from it since it unclipped
            if self.clip_armed and dist < CLIP_ON[0] and ang < CLIP_ON[1]:
                self._hold(d, "hold_fork", "spare_fork", True)
                self.fork_lifted = False
            return
        if bottom > FORK_LIFTED:
            self.fork_lifted = True
        elif self.fork_lifted and bottom < FORK_DOWN and not self._active(d, "hold_module"):
            self._hold(d, "hold_fork", "spare_fork", False)
            self.clip_armed = False

    def _module(self, d) -> None:
        """The fork's hooks catch in the hole (the nut off): the module is held; it lets go once
        the module lies on the table. The holder lets go at ``MODULE_REMOVE_SWING``."""
        r_d, _ = self._frame(d, "door")
        r_m, _ = self._frame(d, "module")
        rel = r_d.T @ r_m
        self.swing_deg = float(np.degrees(np.arctan2(rel[2, 1], rel[1, 1])))
        holders = (self.eq["holder0"], self.eq["holder1"])
        if d.eq_active[holders[0]] and self.swing_deg >= dm.MODULE_REMOVE_SWING - 0.5:
            d.eq_active[list(holders)] = 0
        if not self._active(d, "hold_module"):
            if not self._active(d, "hold_fork") or self._active(d, "nut_on"):
                return
            hole = d.site("module_hole").xpos
            axis = r_m @ dm.hole_axis()
            r_t, p_t = self._frame(d, "tool0")
            hooks = p_t + r_t[:, 2] * (dm.FORK_BACK + dm.FORK_HOOK)
            dist = np.linalg.norm(hooks - (hole + axis * dm.HOOK_DEPTH))
            ang = np.degrees(np.arccos(np.clip(r_t[:, 2] @ -axis, -1, 1)))
            if dist < HOOK_IN[0] and ang < HOOK_IN[1]:
                self._hold(d, "hold_module", "module", True)
            return
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} & self.module_geoms and {c.geom1, c.geom2} & self.table:
                self._hold(d, "hold_module", "module", False)
                return

    def state(self, d) -> dict:
        return {
            "nut_turns": round(float(self.turns), 2),
            "socket_on_nut": self.on_nut,
            "socket_to_nut_mm": None if self.along_mm is None else round(float(self.along_mm), 1),
            "nut_off": not self._active(d, "nut_on"),
            "holding": [n for n, e in HELD.items() if self._active(d, e)],
            "module_swing_deg": round(self.swing_deg, 1),
            "holder_on": self._active(d, "holder0"),
            "module_hole": np.round(d.site("module_hole").xpos, 3).tolist(),
            "nut_seat": np.round(d.site("nut_seat").xpos, 4).tolist(),
        }
