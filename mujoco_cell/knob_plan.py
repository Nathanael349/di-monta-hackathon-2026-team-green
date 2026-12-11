"""
Check the knob task (``team_solution.knob``) for collisions, and search its arm shape. Desk only.

    python -m mujoco_cell.knob_plan              clearance of every move   (make knob-plan)
    python -m mujoco_cell.knob_plan --search     the arm shapes that keep the most clearance

The moves are the task's own, for the knob where the CAD has it: home, the far and near looks,
in front of the knob (joint moves: what runs without MoveIt), in to the grip, the turn, the swing
to ``MAX_OPEN`` holding the knob, straight out and home. Each is followed as the server moves it
(joints interpolated) with the door and the knob at their angles, as in ``door_plan``: the 2FG7,
the D455 and the arm against the cell and themselves. In the moves in contact the fingers may
touch the knob and its plate, and keep ``TIPS`` from the door; nothing else may come within
``CLEAR``.
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

from mujoco_cell import world as w
from mujoco_cell.door_plan import STEP_RAD, Clearance
from team_solution import knob as task
from team_solution.door import FOLD, HOME, DoorCell, DoorError, _solve

CLEAR = 0.015  # m
# m: the fingertips to the door while they hold the knob. A set gap, not an approach: they move with
# the door as it opens, and parallel to its edge as the knob turns. Tilted in (APPROACH), the
# corner of a finger comes 5 mm nearer the edge than its middle
TIPS = 0.010
FINGERS = ("finger_a", "finger_b")
KNOB = ("knob", "knob_plate", "knob_stem")


def moves(cell: DoorCell, seed=None, roll: float = task.ROLL, angle: float = task.APPROACH):
    """``(name, joints from start to end, door deg at each, knob deg at each, contact)`` for the
    whole task, the knob where the CAD has it, the bar upright. ``DoorError``: can't plan."""
    t_fc = w.hand_eye()
    n, _, up = task.door_plane(cell)
    disc = task.nominal_disc(cell)
    far_pose = task.look_pose(disc, task.far_view(cell), up, task.FAR, t_fc)
    far = _solve(far_pose, task.FAR_SEED, "far look")
    near, _ = task.near_look(cell, disc, t_fc, far)
    p = task.plan(cell, disc, up, seed=seed, roll=roll, angle=angle)
    turned = float(np.degrees(task.TURN))
    nt = len(p.turn)
    out = [
        ("to the far look", [HOME, task.wrist_first(far), far], [0] * 3, [0] * 3, False),
        ("to the near look", [far, near], [0, 0], [0, 0], False),
        ("in front of the knob", [near, p.pre], [0, 0], [0, 0], False),
        ("in to the knob", [p.pre, *p.approach], [0] * (len(p.approach) + 1),
         [0] * (len(p.approach) + 1), True),
        ("turn the knob", [p.approach[-1], *p.turn], [0] * (nt + 1),
         list(np.linspace(0, turned, nt + 1)), True),
        ("pull the door open", [p.turn[-1], *p.swing], [0, *p.angles],
         [turned] * (len(p.swing) + 1), True),
        ("off the knob", [p.swing[-1], *p.leave], [p.angles[-1]] * (len(p.leave) + 1),
         [turned] * (len(p.leave) + 1), True),
    ]  # fmt: skip
    q = p.leave[-1]
    fold = [q, [q[0], *FOLD, q[5]], [0.0, *FOLD, 0.0], HOME]
    out.append(("fold in, home", fold, [p.angles[-1]] * 4, [0] * 4, False))
    return out


def follow(c: Clearance, joints, doors, knobs, contact: bool) -> dict:
    """The smallest distances along the joint path (``Clearance.at``); in contact, the fingers to
    the door apart: ``"tips"``."""
    best = {"cell": (1.0, ""), "arm": (1.0, "")}
    if contact:
        best["tips"] = (1.0, "")
    for i in range(len(joints) - 1):
        a, b = np.asarray(joints[i]), np.asarray(joints[i + 1])
        k = max(1, int(np.ceil(np.abs(b - a).max() / STEP_RAD)))
        for s in np.linspace(0, 1, k + 1):
            door = doors[i] + s * (doors[i + 1] - doors[i])
            knob = knobs[i] + s * (knobs[i + 1] - knobs[i])
            now = c.at((1 - s) * a + s * b, door, contact, knob)
            if contact:
                now["tips"] = _tips(c)
            best = {key: min(best[key], now[key]) for key in best}
    return best


def _tips(c: Clearance) -> tuple[float, str]:
    """The fingers to the door, as ``c.at`` left the arm."""
    door, fromto = c.m.geom("door_panel").id, np.zeros(6)
    return min((mujoco.mj_geomDistance(c.m, c.d, c.m.geom(f).id, door, 0.2, fromto),
                f"{f} - door_panel") for f in FINGERS)  # fmt: skip


def short(best: dict) -> list[str]:
    """What in ``follow``'s result is closer than allowed."""
    need = {"cell": CLEAR, "arm": CLEAR, "tips": TIPS}
    return [f"{k} {d * 100:.1f} cm ({who})" for k, (d, who) in best.items() if d < need[k]]


def clearance(cabinet=None) -> Clearance:
    model, _ = w.build(cabinet=cabinet, lock="thandle", gripper="2fg7")
    return Clearance(model, touch=FINGERS, door=(*KNOB, "door_panel"))


def check(cell: DoorCell | None = None, seed=None, c: Clearance | None = None) -> list:
    """``(move, Clearance.at's dict)`` for every move of the task."""
    cell = cell or DoorCell.load()
    c = c or clearance()
    return [(name, follow(c, q, d, k, contact)) for name, q, d, k, contact in moves(cell, seed)]


def _margin(best: dict) -> tuple[float, str]:
    """The worst distance against what's allowed for it (m beyond its limit; < 0: too close)."""
    need = {"cell": CLEAR, "arm": CLEAR, "tips": TIPS}
    return min((d - need[k], who) for k, (d, who) in best.items())


def search(cell: DoorCell | None = None, tries: int = 12, angles=(10, 15)) -> list:
    """Ways in (``angles``, deg, and both rolls) and arm shapes (IK from many seeds): each
    followed through the whole task, the worst clearance of each, best first: ``(clearance,
    where, angle, roll, grip joints)``."""
    cell = cell or DoorCell.load()
    c, rng = clearance(), np.random.default_rng(1)
    seeds = [task.GRIP_SEED] + [list(rng.uniform(-np.pi, np.pi, 6)) for _ in range(tries)]
    out = []
    for angle in angles:
        for roll in (1.0, -1.0):
            seen = []
            for seed in seeds:
                try:
                    ms = moves(cell, seed, roll, np.radians(angle))
                except DoorError:
                    continue
                grip = ms[3][1][0]
                if any(np.allclose(grip, s, atol=0.1) for s in seen):
                    continue
                seen.append(grip)
                worst = min((_margin(follow(c, q, d, k, ct)), name)
                            for name, q, d, k, ct in ms)  # fmt: skip
                out.append((worst[0][0], f"{worst[1]}: {worst[0][1]}", angle, roll,
                            [round(v, 2) for v in grip]))  # fmt: skip
                print(f"{worst[0][0] * 100:5.1f} cm  in at {angle} deg, roll {roll:+.0f}, "
                      f"{out[-1][4]}  {out[-1][1]}", flush=True)  # fmt: skip
    return sorted(out, key=lambda r: -r[0])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mujoco_cell.knob_plan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--search", action="store_true", help="search the arm shape (minutes)")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW",
                    help="the cabinet moved from the CAD (m, m, deg); 10.12.: 0.0868 0.0083 1.91",
                    )  # fmt: skip
    args = ap.parse_args(argv)
    cell = DoorCell.load()
    cab = None
    if args.cabinet:
        from team_solution.door import cabinet_offset

        cab = cabinet_offset(cell, *args.cabinet)
        cell = cell.moved(cab)
    if args.search:
        print("best:")
        for dist, where, angle, roll, grip in search()[:5]:
            print(f"{dist * 100:5.1f} cm  in at {angle} deg, roll {roll:+.0f}, {grip}  {where}")
        return
    print(f"{'move':22s} {'to the cell':>40s}   {'to itself':>40s}   fingertips to the door")
    for name, best in check(cell, c=clearance(w.cabinet_offset(*args.cabinet) if cab is not None
                                                else None)):  # fmt: skip
        cols = [f"{d * 100:5.1f} cm {who:>32s}" for d, who in (best["cell"], best["arm"])]
        tips = f"{best['tips'][0] * 100:5.1f} cm" if "tips" in best else "    -   "
        flag = "   <-- too close" if short(best) else ""
        print(f"{name:22s} {cols[0]}   {cols[1]}   {tips}{flag}")


if __name__ == "__main__":
    main()
