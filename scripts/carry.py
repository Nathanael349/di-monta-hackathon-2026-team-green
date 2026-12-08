"""
Carry the module, upright on the jaws, from in front of the door to a stand on the robot table.

    .venv/bin/python scripts/carry.py            plan to the best stand place found, check it
    .venv/bin/python scripts/carry.py shifted    the same path with the machine 4 cm off

The module rides with the flange and is an obstacle like any arm link. The tool stays upright
(only position and heading change), because a tilted module overloads the fingers. Planned in
(x, y, z, heading) with RRT-Connect; the joint waypoints are then given to SimHardware, which
refuses what the real server would refuse. Cabinet leaning 4 deg to the lock side. Not modelled:
the jaws themselves, cables, the stand's own shape. No videos on purpose.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from team_solution import cell_model as c
from team_solution.geometry import ik, matrix_to_posture
from team_solution.sim_hw import SimHardware

sys.path.insert(0, str(Path(__file__).parent))
import module_physics as mp  # noqa: E402

LEAN = {"tilt_back_deg": 0.0, "tilt_side_deg": 4.0}
TO_FLANGE = c.FINGERTIP - (c.BODY - c.PLATFORM)  # finger platform -> flange
LEDGE = TO_FLANGE + 0.020  # flange -> under the module
CRANK = 0.040  # gripper axis further from the door than the jaws
PULL = 0.056 * 0.52 + 0.14  # bottom already past plumb, plus the straight pull
LIFT = 0.010  # real rise
OUT = Path("data/carry_path.json")


class Cell:
    def __init__(self, shift=(0.0, 0.0)):
        cfg = dict(c.settings(), **LEAN)
        cfg["hinge_x"] += shift[0]
        cfg["hinge_y"] += shift[1]
        self.cfg = cfg
        with mp.true_depth():
            self.model, self.data = c.build(cfg=cfg)
        m = self.model
        c.pose(m, self.data, c.HOME, cfg["door_open"])
        self.module_geoms = {i for i in range(m.ngeom) if m.geom(i).name.startswith("env_module")}
        for i in self.module_geoms:  # collides with everything, like part of the arm
            m.geom_contype[i], m.geom_conaffinity[i] = 1, 3
        self.holding = {
            i for i in range(m.ngeom) if m.geom(i).name in ("finger_l", "finger_r", "gripper")
        }
        self.module = m.body("module").id
        door = self.data.body("door")
        self.door_rot, self.door_pos = door.xmat.reshape(3, 3).copy(), door.xpos.copy()
        self._grasp()

    def _grasp(self) -> None:
        """The flange pose at the end of the removal, and where the module is then."""
        heading = np.radians(self.cfg["machine_yaw"] - 90 - self.cfg["door_open"])

        def world(depth, height):
            point = c.door_point(c.MODULE_FROM_HINGE, height, depth)
            return c.to_world(point, self.cfg, heading)

        up = world(0, 1.5) - world(0, 0.5)
        up /= np.linalg.norm(up)
        out = world(1.0, 1.0) - world(0.0, 1.0)  # from the plate towards the robot's side
        out /= np.linalg.norm(out)
        mid = mp.BACK + mp.HALF  # module's mid-depth when fastened
        # module moved by `out` and up; the ledge is under its bottom, the flange below and behind
        ledge = world(mid + PULL, c.MODULE_BOTTOM + LIFT)
        flange = ledge + out * CRANK - up * LEDGE
        x_axis = out - up * (out @ up)
        x_axis /= np.linalg.norm(x_axis)
        self.grasp_rot = np.column_stack([x_axis, np.cross(up, x_axis), up])
        self.start_flange = flange
        shift = out * PULL + up * LIFT
        # module relative to the flange: fixed from now on
        self.rel_pos = self.grasp_rot.T @ (self.door_pos + shift - flange)
        self.rel_rot = self.grasp_rot.T @ self.door_rot
        # the same orientation with the tool exactly vertical, for carrying
        z = np.array([0, 0, 1.0])
        x = self.grasp_rot[:, 0] - z * self.grasp_rot[2, 0]
        x /= np.linalg.norm(x)
        self.level_rot = np.column_stack([x, np.cross(z, x), z])
        self.start_heading = 0.0

    def rotation(self, heading: float, upright: float = 1.0) -> np.ndarray:
        """Tool vertical, turned by `heading`; `upright` 0 is the tilted grasp pose."""
        base = self.level_rot if upright >= 1 else self.grasp_rot
        cos, sin = np.cos(heading), np.sin(heading)
        return np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.0]]) @ base

    def solve(self, state, seed, upright: float = 1.0):
        """Joints for flange state (x, y, z, heading) if free of collisions, else None."""
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = self.rotation(state[3], upright), state[:3]
        q = ik(matrix_to_posture(t), seed, [0.0] * 6, iterations=60)
        if q is None:
            return None
        q = np.array(q)
        if abs(q[5]) > np.radians(c.CABLE_WRIST3) or np.abs(q - seed).max() > 0.6:
            return None
        return None if self.hits(q) else q

    def hits(self, q) -> set[str]:
        data = self.data
        c.pose(self.model, data, q, grip=0.063)
        rot = data.body("tool0").xmat.reshape(3, 3)
        pos = data.body("tool0").xpos
        # carry the module along: its body is a child of the door
        world_pos = pos + rot @ self.rel_pos
        world_rot = rot @ self.rel_rot
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (self.door_rot.T @ world_rot).ravel())
        self.model.body_pos[self.module] = self.door_rot.T @ (world_pos - self.door_pos)
        self.model.body_quat[self.module] = quat
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_collision(self.model, data)
        found = set()
        for con in data.contact:
            if con.dist > -0.0005:
                continue
            a, b = con.geom1, con.geom2
            if a in self.module_geoms or b in self.module_geoms:
                other = b if a in self.module_geoms else a
                if other in self.module_geoms or other in self.holding:
                    continue
                name = (
                    self.model.geom(other).name
                    or self.model.body(self.model.geom_bodyid[other]).name
                )
                found.add("module on " + name.removeprefix("env_").rstrip("0123456789"))
            else:
                names = [self.model.geom(g).name for g in (a, b)]
                env = [n.startswith("env_") for n in names]
                if env[0] != env[1]:
                    found.add(names[env.index(True)][4:].rstrip("0123456789"))
                elif not any(env):
                    found.add("arm on itself")
        flange = data.body("tool0").xpos
        if not (np.abs(flange[:2]).max() <= 1.4 and 0.05 <= flange[2] <= 1.6):
            found.add("outside the server's box")
        return found

    def straight(self, a, qa, b, step: float = 0.03):
        """Joint list along a straight line in state space, or None if it is blocked."""
        gap = max(np.linalg.norm(b[:3] - a[:3]) / step, abs(b[3] - a[3]) / 0.08)
        n = max(1, int(np.ceil(gap)))
        qs, q = [], qa
        for i in range(1, n + 1):
            q = self.solve(a + (b - a) * i / n, q)
            if q is None:
                return None
            qs.append(q)
        return qs


def plan(cell: Cell, start, q_start, goal, seed: int = 0, iterations: int = 1500):
    """RRT-Connect from `start` to `goal`. Returns [(state, joints)] or None."""
    rng = np.random.default_rng(seed)
    direct = cell.straight(start, q_start, goal)
    if direct is not None:
        return [(start, q_start), (goal, direct[-1])]
    low = np.array([-0.9, -1.15, 0.15, -np.pi])
    high = np.array([0.9, 0.6, 1.0, np.pi])
    weight = np.array([1.0, 1.0, 1.0, 0.25])
    trees = [[(start, q_start, None)], []]
    # the far end needs joints of its own: reach the goal from several arm postures
    for _ in range(40):
        s = np.array(c.HOME) if not trees[1] else rng.uniform(-np.pi, np.pi, 6)
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = cell.rotation(goal[3]), goal[:3]
        q = ik(matrix_to_posture(t), s, [0.0] * 6, iterations=150)
        if q is not None and not cell.hits(np.array(q)):
            q = np.array(q)
            if abs(q[5]) <= np.radians(c.CABLE_WRIST3):
                trees[1].append((goal, q, None))
        if len(trees[1]) >= 4:
            break
    if not trees[1]:
        return None

    def nearest(tree, x):
        return min(range(len(tree)), key=lambda i: np.linalg.norm((tree[i][0] - x) * weight))

    def grow(tree, x, reach=0.15):
        i = nearest(tree, x)
        a, qa, _ = tree[i]
        d = np.linalg.norm((x - a) * weight)
        b = x if d <= reach else a + (x - a) * reach / d
        qs = cell.straight(a, qa, b)
        if qs is None:
            return None
        tree.append((b, qs[-1], i))
        return len(tree) - 1

    def walk(tree, i):
        out = []
        while i is not None:
            out.append((tree[i][0], tree[i][1]))
            i = tree[i][2]
        return out

    for k in range(iterations):
        a, b = (0, 1) if k % 2 == 0 else (1, 0)
        i = grow(trees[a], rng.uniform(low, high))
        if i is None:
            continue
        x, qx = trees[a][i][0], trees[a][i][1]
        while True:  # connect the other tree towards it
            j = grow(trees[b], x)
            if j is None:
                break
            y, qy = trees[b][j][0], trees[b][j][1]
            if np.linalg.norm((y - x) * weight) < 1e-9:
                if np.abs(qy - qx).max() > 0.1:  # same place, other arm posture
                    break
                first, second = (i, j) if a == 0 else (j, i)
                return walk(trees[0], first)[::-1] + walk(trees[1], second)[1:]
    return None


def shortcut(cell: Cell, path, tries: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        qs = cell.straight(path[i][0], path[i][1], path[j][0])
        if qs is not None and np.abs(qs[-1] - path[j][1]).max() < 0.1:
            path = path[: i + 1] + path[j:]
    return path


def dense(cell: Cell, path):
    """Every checked joint position along the path."""
    qs = [path[0][1]]
    for (a, _, *_), (b, _, *_) in zip(path, path[1:], strict=False):
        part = cell.straight(a, qs[-1], b)
        if part is None:
            return None
        qs += part
    return qs


def stands(cell: Cell):
    """
    Where the module could be set down: (place, flange state, stand top). The wrist hangs below
    the jaws, so the stand has to be tall; try beside the table as well as over it.
    """
    for top in (0.35, 0.45, 0.55, 0.65):
        for x, y in (
            (-0.9, -0.5),
            (0.9, -0.5),
            (-1.0, -0.15),
            (1.0, -0.15),
            (-0.8, 0.3),
            (0.8, 0.3),
            (-0.55, -0.7),
            (0.65, -0.7),
            (-0.35, 0.8),
            (0.35, 0.8),
        ):
            for heading in (0.0, np.pi / 2, -np.pi / 2, np.pi):
                rot = cell.rotation(heading)
                flange = np.array([x, y, top - LEDGE]) + rot[:, 0] * CRANK
                yield np.array([x, y]), np.array([*flange, heading]), top


def free_goal(cell: Cell, goal, tries: int = 10, seed: int = 0) -> bool:
    """Is there any arm posture at this state that touches nothing?"""
    rng = np.random.default_rng(seed)
    for k in range(tries):
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = cell.rotation(goal[3]), goal[:3]
        q = ik(
            matrix_to_posture(t),
            np.array(c.HOME) if k == 0 else rng.uniform(-np.pi, np.pi, 6),
            [0.0] * 6,
            iterations=100,
        )
        if q is not None and abs(q[5]) <= np.radians(c.CABLE_WRIST3) and not cell.hits(np.array(q)):
            return True
    return False


def grasp_start(cell: Cell):
    """Arm posture at the end of the removal, then turned upright."""
    rng = np.random.default_rng(0)
    state = np.array([*cell.start_flange, 0.0])
    for attempt in range(40):
        seed = np.array(c.HOME) if attempt == 0 else rng.uniform(-np.pi, np.pi, 6)
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = cell.grasp_rot, state[:3]
        q = ik(matrix_to_posture(t), seed, [0.0] * 6, iterations=150)
        if q is None or abs(q[5]) > np.radians(c.CABLE_WRIST3):
            continue
        q = np.array(q)
        if cell.hits(q):
            continue
        level = cell.solve(state, q)
        if level is not None:
            yield state, q, level


def carry() -> dict | None:
    cell = Cell()
    for state, q_grasp, q_level in grasp_start(cell):
        away = state + [0, 0.12, 0, 0]  # first straight towards the robot, clear of the door
        qs = cell.straight(state, q_level, away)
        if qs is None:
            continue
        tried = 0
        for place, goal, top in stands(cell):
            above = goal + [0, 0, 0.06, 0]
            if not (free_goal(cell, goal) and free_goal(cell, above)):
                continue
            tried += 1
            path = plan(cell, away, qs[-1], above, iterations=700)
            if path is None:
                continue
            path = shortcut(cell, path)
            down = cell.straight(above, path[-1][1], goal)
            if down is None:
                continue
            joints = [q_grasp, q_level, *qs, *dense(cell, path)[1:], *down]
            return {
                "place_xy": place.round(3).tolist(),
                "heading_deg": float(np.degrees(goal[3]).round(1)),
                "stand_top_m": top,
                "waypoints": [q.round(4).tolist() for q in joints],
                "corners": len(path),
            }
        print(
            f"  {tried} free set-down poses, none connected to from this start posture", flush=True
        )
    return None


def check_server(result: dict) -> None:
    """Would the server accept these moves? Joint limits, workspace box, speed."""
    hw = SimHardware()
    hw.q = list(result["waypoints"][0])
    r = hw.move_path(result["waypoints"][1:], speed=0.3)
    print(f"  SimHardware move_path: {r['status']}")


def verify(result: dict, shift=(0.0, 0.0)) -> set[str]:
    """Walk the path finely, with the machine moved by `shift`, and collect what is touched."""
    cell = Cell(shift)
    found = set()
    qs = np.array(result["waypoints"])
    for a, b in zip(qs, qs[1:], strict=False):
        for s in np.linspace(0, 1, 6):
            found |= cell.hits(a + (b - a) * s)
    return found


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "shifted":
        result = json.loads(OUT.read_text())
        for shift in ((0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)):
            hit = verify(result, shift)
            print(
                f"  machine moved {shift[0] * 100:+.0f}, {shift[1] * 100:+.0f} cm: {sorted(hit) or 'clear'}"
            )
        return
    result = carry()
    if result is None:
        print("no carry path found")
        return
    q = np.degrees(np.array(result["waypoints"]))
    print(
        f"  stand top {result['stand_top_m']} m above the base, at x, y = {result['place_xy']}, "
        f"heading {result['heading_deg']} deg"
    )
    print(
        f"  {len(q)} waypoints; largest step between two {np.abs(np.diff(q, axis=0)).max():.1f} deg"
    )
    print(f"  travel per joint (deg): {np.abs(np.diff(q, axis=0)).sum(0).round(0).tolist()}")
    print("  touched along it:", sorted(verify(result)) or "nothing")
    check_server(result)
    OUT.write_text(json.dumps(result))
    print(f"  saved {OUT}")


if __name__ == "__main__":
    main()
