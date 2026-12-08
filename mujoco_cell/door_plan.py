"""
Check the door task's plan for collisions, and search its grip. Desk only (MuJoCo's geometry).

    python -m mujoco_cell.door_plan              clearance of every stage   (make door-plan)
    python -m mujoco_cell.door_plan --search     the grips that keep the most clearance

The plan is ``team_solution.door``'s own stages (``plan_push``, ``plan_open``, ``plan_leave``),
from home to the knob, the push, onto the door's edge, the swing to ``MAX_OPEN`` and home. Each
is followed as the server moves it (joints interpolated) and, every ``STEP_RAD`` of joint motion,
the distance taken between every collision shape of the arm, the ECBPi, its cup and the D455
on one side, and the door, knob, cabinet, table and floor on the other, and between arm links
that aren't neighbours. The cup touching the knob or the door is allowed where the stage says
so. Shapes are the convex hulls of the CAD: a little bigger than the parts.
"""

from __future__ import annotations

import argparse
import itertools

import mujoco
import numpy as np

from mujoco_cell import world as w
from team_solution import door as task

STEP_RAD = 0.05  # joint motion between checks
CLEAR = 0.015  # m: the plan keeps at least this from everything (tests)
TOOL = ("cup",)  # may touch the door or knob where a stage says so
RIGID = {"wrist_3_link", "flange_plate", "ecbpi", "cup", "d455_body"}  # move as one


class Clearance:
    """Distances between the arm (with its tool and camera) and the cell, and the arm itself."""

    def __init__(self, model=None) -> None:
        self.m = model if model is not None else w.build()[0]
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.arm = w.arm_qpos_index(m)
        self.door = m.joint("door").qposadr[0]
        tool = ("tool0", "d455")
        arm = [g for g in range(m.ngeom) if m.geom_contype[g]
               and (m.geom_group[g] == 3 or m.body(m.geom_bodyid[g]).name in tool)]  # fmt: skip
        cell = [m.geom(n).id for n in ("door_panel", "knob", "machine", "table", "floor",
                                       "base_plate")]  # fmt: skip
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
        door = ("door_panel", "knob")
        self.touch = [(a, c) for a, c in env
                      if self.name(a) in TOOL and self.name(c) in door]  # fmt: skip

    def name(self, g: int) -> str:
        return self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name

    def at(self, joints, door_deg: float, contact: bool = False) -> dict:
        """The smallest distance (m, < 0: overlapping) and between what: ``"cell"`` (the arm to
        the door, knob, cabinet, table, floor) and ``"arm"`` (the arm to itself)."""
        self.d.qpos[self.arm], self.d.qpos[self.door] = joints, np.radians(door_deg)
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


def stages(cell, pop_deg: float = task.POP_DEG, end_deg: float = task.MAX_OPEN) -> list:
    """The task's stages, as ``open_door`` runs them, the door popping ``pop_deg`` and latching
    at ``end_deg``."""
    push = task.plan_push(cell, pop_deg)
    opening = task.plan_open(cell, pop_deg, end_deg=end_deg)
    return push + opening + task.plan_leave(cell, end_deg, opening[-1].waypoints[-1])


def check(cell=None, pop_deg: float = task.POP_DEG, end_deg: float = task.MAX_OPEN,
          clearance: Clearance | None = None) -> list[tuple[str, dict]]:  # fmt: skip
    """``(stage, Clearance.stage)`` for every stage, from home."""
    cell = cell or task.DoorCell.load()
    c = clearance or Clearance()
    out, q = [], task.HOME
    for st in stages(cell, pop_deg, end_deg):
        out.append((st.name, c.stage(q, st)))
        q = st.waypoints[-1]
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
                q = task.plan_open(trial, pop_deg, seed)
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
    ap.add_argument("--pop", type=float, default=task.POP_DEG, help="door angle at the grip")
    ap.add_argument("--end", type=float, default=task.MAX_OPEN, help="door angle at the latch")
    args = ap.parse_args(argv)
    if args.search:
        for dist, height, roll, q0, who in search(pop_deg=args.pop)[:10]:
            print(f"{dist * 100:5.1f} cm  edge at {height} m, roll {roll:3d} deg, {q0}  {who}")
        return
    print(f"{'stage':22s} {'to the cell':>40s}   {'to itself':>40s}")
    for name, best in check(pop_deg=args.pop, end_deg=args.end):
        cols = [f"{d * 100:5.1f} cm {who:>32s}" for d, who in (best["cell"], best["arm"])]
        flag = "" if min(best.values())[0] >= CLEAR else "   <-- too close"
        print(f"{name:22s} {cols[0]}   {cols[1]}{flag}")


if __name__ == "__main__":
    main()
