"""
Check the door task's plan for collisions, and search its grip. Desk only (MuJoCo's geometry).

    python -m mujoco_cell.door_plan              clearance of every stage   (make door-plan)
    python -m mujoco_cell.door_plan --cabinet DX DY YAW LEAN_AWAY LEAN_X     ... cabinet moved
    python -m mujoco_cell.door_plan --range      every cabinet pose in POSES (sets door.CHECKED)
    python -m mujoco_cell.door_plan --search     the grips that keep the most clearance

The plan is ``team_solution.door``'s own stages (``plan_push``, ``plan_open``: the way off the
door from every angle the swing can stop at), from home to the knob, the push, onto the door's
edge, the swing to ``MAX_OPEN`` and home; for a moved cabinet, pinned to the CAD's plan. Each
is followed as the server moves it (joints interpolated) and, every ``STEP_RAD`` of joint motion,
the distance taken between every collision shape of the arm, the ECBPi, its cup and the D455
on one side, and the door, knob, cabinet, table and floor on the other, and between arm links
that aren't neighbours. The cup touching the knob or the door is allowed where the stage says
so. Shapes are the convex hulls of the CAD: a little bigger than the parts.
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing

import mujoco
import numpy as np

from mujoco_cell import world as w
from team_solution import door as task

STEP_RAD = 0.05  # joint motion between checks
CLEAR = 0.015  # m: the plan keeps at least this from everything (tests)
TOOL = ("cup",)  # may touch the door or knob where a stage says so
RIGID = {"wrist_3_link", "flange_plate", "ecbpi", "cup", "d455_body",  # move as one
         "twofg_body", "finger_a", "finger_b"}  # fmt: skip
CELL = ("door_panel", "knob", "knob_plate", "knob_stem", "machine", "table", "floor", "base_plate")


class Clearance:
    """Distances between the arm (with its tool and camera) and the cell, and the arm itself."""

    def __init__(self, model=None, touch=TOOL, door=("door_panel", "knob")) -> None:
        """``touch`` may touch ``door`` (geom names) in a stage that says so (``contact``)."""
        self.m = model if model is not None else w.build()[0]
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.arm = w.arm_qpos_index(m)
        self.door = m.joint("door").qposadr[0]
        self.knob = m.joint("knob").qposadr[0]
        tool = ("tool0", "d455")
        arm = [g for g in range(m.ngeom) if m.geom_contype[g]
               and (m.geom_group[g] == 3 or m.body(m.geom_bodyid[g]).name in tool)]  # fmt: skip
        cell = [m.geom(n).id for n in CELL if w.has(m, "geom", n)]
        self.d.qpos[self.arm] = task.HOME
        mujoco.mj_kinematics(m, self.d)
        fromto = np.zeros(6)
        own = [(a, b) for a, b in itertools.combinations(arm, 2)  # links apart at home
               if not {self.name(a), self.name(b)} <= RIGID
               and mujoco.mj_geomDistance(m, self.d, a, b, 0.05, fromto) > 0.01]  # fmt: skip
        base = ("base_link_inertia", "shoulder_link")  # sit on the table, turn above it
        env = [(a, c) for a in arm for c in cell
               if not (self.name(a) in base and self.name(c) in ("table", "base_plate"))
               and self.name(a) != "base_link_inertia"]  # fmt: skip
        self.pairs, self.env = env + own, set(env)
        self.touch = [(a, c) for a, c in env
                      if self.name(a) in touch and self.name(c) in door]  # fmt: skip

    def name(self, g: int) -> str:
        return self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name

    def at(self, joints, door_deg: float, contact: bool = False, knob_deg: float = 0.0) -> dict:
        """The smallest distance (m, < 0: overlapping) and between what: ``"cell"`` (the arm to
        the door, knob, cabinet, table, floor) and ``"arm"`` (the arm to itself)."""
        self.d.qpos[self.arm], self.d.qpos[self.door] = joints, np.radians(door_deg)
        self.d.qpos[self.knob] = np.radians(knob_deg)
        mujoco.mj_kinematics(self.m, self.d)
        best, fromto = {"cell": (1.0, ""), "arm": (1.0, "")}, np.zeros(6)
        for a, b in self.pairs:
            if contact and (a, b) in self.touch:
                continue
            dist = mujoco.mj_geomDistance(self.m, self.d, a, b, 0.2, fromto)
            kind = "cell" if (a, b) in self.env else "arm"
            if dist < best[kind][0]:
                best[kind] = (dist, f"{self.name(a)} - {self.name(b)}")
        return best

    def stage(self, start, stage: task.Stage) -> dict:
        """The smallest distances along ``stage`` from joints ``start``, as ``at``."""
        points = [list(start), *stage.waypoints]
        doors = stage.door
        assert len(doors) == len(points), f"{stage.name}: a door angle per waypoint and the start"
        best = {"cell": (1.0, ""), "arm": (1.0, "")}
        for (a, da), (b, db) in zip(zip(points, doors), zip(points[1:], doors[1:]), strict=False):
            a, b = np.asarray(a), np.asarray(b)
            n = max(1, int(np.ceil(np.abs(b - a).max() / STEP_RAD)))
            for s in np.linspace(0, 1, n + 1):
                now = self.at((1 - s) * a + s * b, da + s * (db - da), stage.contact)
                best = {k: min(best[k], now[k]) for k in best}
        return best


def check(pop_deg: float = task.POP_DEG, cabinet=None, ref=None) -> list[tuple[str, dict]]:
    """
    ``(stage, Clearance.stage)`` for every stage of the task, from home, as ``open_door`` plans
    it: the door popping ``pop_deg``, the cabinet at ``cabinet`` (4x4, ``world.cabinet_offset``;
    the plan pinned to the CAD's) and the cell built with it there. The way off the door and
    home is checked from every angle the swing can stop at; the worst is reported.
    """
    ref = ref or task.DoorCell.load()
    c = Clearance(w.build(cabinet=cabinet)[0] if cabinet is not None else None)
    push = task.plan_push(ref, pop_deg, cabinet)
    opening, leaves = task.plan_open(ref, pop_deg, cabinet=cabinet)
    out, q = [], task.HOME
    for st in push + opening:
        out.append((st.name, c.stage(q, st)))
        q = st.waypoints[-1]
    swing = opening[-1]
    worst: dict = {}
    for i in task.stops(len(swing.waypoints)):
        q = swing.waypoints[i]
        for st in leaves[swing.door[i + 1]]:
            got = c.stage(q, st)
            worst[st.name] = {k: min(worst.get(st.name, got)[k], got[k]) for k in got}
            q = st.waypoints[-1]
    return out + list(worst.items())


POSES = {  # the cabinet poses the plan is checked for: world.cabinet_offset's arguments
    "dx": (-0.05, 0.0, 0.05), "dy": (-0.05, 0.0, 0.05), "yaw": (-3.0, 0.0, 3.0),
    "lean_away": (-4.0, 0.0, 4.0), "lean_x": (-4.0, 0.0, 4.0),
}  # fmt: skip


def _check_one(job) -> tuple:
    args, pop = job
    try:
        res = check(pop, w.cabinet_offset(*args))
        name, best = min(res, key=lambda r: min(r[1].values())[0])
        dist, who = min(best.values())
        return (args, pop, dist, f"{name}: {who}")
    except task.DoorError as err:
        return (args, pop, -1.0, str(err))


def check_range(pops=(task.POP_RANGE[0], task.POP_RANGE[1]), poses=POSES, log=None) -> list:
    """``check`` for every combination of ``poses`` and ``pops``, on all cores: ``(args, pop,
    worst distance, where)``, a failure to plan as distance -1."""
    jobs = [(args, pop) for args in itertools.product(*poses.values()) for pop in pops]
    out = []
    with multiprocessing.Pool() as pool:
        for row in pool.imap(_check_one, jobs):
            out.append(row)
            if log:
                log(row)
    return out


def search(cell=None, pop_deg: float = task.POP_DEG) -> list:
    """Grips on the door's free edge (heights, the cup's roll) and arm configurations (IK from
    several seeds), each followed through the whole swing: the clearance of each, best first."""
    cell = cell or task.DoorCell.load()
    c, rng, out = Clearance(), np.random.default_rng(1), []
    seeds = [task.GRIP_SEED, task.KNOB_SEED]
    seeds += [list(rng.uniform(-np.pi, np.pi, 6)) for _ in range(10)]
    for height, roll in itertools.product((0.8, 1.0, 1.15, 1.4), range(0, 360, 45)):
        grab = np.r_[cell.grab[0], height, cell.grab[2]]
        trial = task.DoorCell(**{**cell.__dict__, "grab": grab})
        task.GRIP_ROLL = np.radians(roll)
        starts = []
        for seed in seeds:
            try:
                q, _ = task.plan_open(trial, pop_deg, seed=seed)
            except task.DoorError:
                continue
            q0 = q[-1].waypoints[0]
            jumps = np.abs(np.diff(q[-1].waypoints, axis=0)).max()
            if jumps > 0.35 or any(np.allclose(q0, s, atol=0.1) for s in starts):
                continue  # flips somewhere along the swing, or a branch already seen
            starts.append(q0)
            worst = min(min(c.stage(q[i - 1].waypoints[-1], q[i]).values()) for i in (1, 2))
            out.append((worst[0], height, roll, [round(v, 2) for v in q0], worst[1]))
    task.GRIP_ROLL = np.radians(270)
    return sorted(out, key=lambda r: -r[0])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mujoco_cell.door_plan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--search", action="store_true", help="search the grip (a few minutes)")
    ap.add_argument("--range", action="store_true", help="every cabinet pose in POSES")
    ap.add_argument("--pop", type=float, default=task.POP_DEG, help="door angle at the grip")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="the cabinet away from the CAD: world.cabinet_offset")  # fmt: skip
    args = ap.parse_args(argv)
    if args.search:
        for dist, height, roll, q0, who in search(pop_deg=args.pop)[:10]:
            print(f"{dist * 100:5.1f} cm  edge at {height} m, roll {roll:3d} deg, {q0}  {who}")
        return
    if args.range:

        def show(row):
            flag = "" if row[2] >= CLEAR else "  <-- too close" if row[2] > -1 else "  <-- no plan"
            print(f"{str(row[0]):38s} pop {row[1]:4.1f}  {row[2] * 100:6.1f} cm  {row[3]}{flag}",
                  flush=True)  # fmt: skip

        rows = check_range(log=show)
        bad = [r for r in rows if r[2] < CLEAR]
        print(f"{len(rows) - len(bad)} of {len(rows)} keep {CLEAR * 100:g} cm")
        return
    t = w.cabinet_offset(*args.cabinet) if args.cabinet else None
    print(f"{'stage':22s} {'to the cell':>40s}   {'to itself':>40s}")
    for name, best in check(args.pop, t):
        cols = [f"{d * 100:5.1f} cm {who:>32s}" for d, who in (best["cell"], best["arm"])]
        flag = "" if min(best.values())[0] >= CLEAR else "   <-- too close"
        print(f"{name:22s} {cols[0]}   {cols[1]}{flag}")


if __name__ == "__main__":
    main()
