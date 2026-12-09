"""
Check the knob task (``team_solution.knob``) for collisions, and search its arm shape. Desk only.

    python -m mujoco_cell.knob_plan              clearance of every move   (make knob-plan)
    python -m mujoco_cell.knob_plan --search     the arm shapes that keep the most clearance

The moves are the task's own, for the knob where the CAD has it: home, the far and near looks,
in front of the knob (joint moves: what runs without MoveIt), in to the grip, the turn, the swing
to ``MAX_OPEN`` holding the knob, straight out and home. Each is followed as the server moves it
(joints interpolated) with the door and the knob at their angles, as in ``door_plan``: the 2FG7,
the D455 and the arm against the cell and themselves. In the moves in contact the fingers may
touch the knob and its plate; nothing else may come within ``CLEAR``.
"""

from __future__ import annotations

import argparse

import numpy as np

from mujoco_cell import world as w
from mujoco_cell.door_plan import STEP_RAD, Clearance
from team_solution import knob as task
from team_solution.door import FOLD, HOME, DoorCell, DoorError, _solve

CLEAR = 0.015  # m
FINGERS = ("finger_a", "finger_b")
KNOB = ("knob", "knob_plate", "knob_stem")


def moves(cell: DoorCell, seed=None, roll: float = task.ROLL):
    """``(name, joints from start to end, door deg at each, knob deg at each, contact)`` for the
    whole task, the knob where the CAD has it, the paddle upright. ``DoorError``: can't plan."""
    t_fc = w.hand_eye()
    n, _, up = task.door_plane(cell)
    disc = task.nominal_disc(cell)
    far = _solve(task.look_pose(disc, n, up, task.FAR, t_fc), task.GRIP_SEED, "far look")
    near = _solve(task.look_pose(disc, n, up, task.NEAR, t_fc), far, "near look")
    p = task.plan(cell, disc, up, seed=seed, roll=roll)
    turned = float(np.degrees(task.TURN))
    nt = len(p.turn)
    out = [
        ("to the far look", [HOME, far], [0, 0], [0, 0], False),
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
    """The smallest distances along the joint path (``Clearance.at``)."""
    best = {"cell": (1.0, ""), "arm": (1.0, "")}
    for i in range(len(joints) - 1):
        a, b = np.asarray(joints[i]), np.asarray(joints[i + 1])
        k = max(1, int(np.ceil(np.abs(b - a).max() / STEP_RAD)))
        for s in np.linspace(0, 1, k + 1):
            door = doors[i] + s * (doors[i + 1] - doors[i])
            knob = knobs[i] + s * (knobs[i + 1] - knobs[i])
            now = c.at((1 - s) * a + s * b, door, contact, knob)
            best = {key: min(best[key], now[key]) for key in best}
    return best


def clearance(cabinet=None) -> Clearance:
    model, _ = w.build(cabinet=cabinet, lock="thandle", gripper="2fg7")
    return Clearance(model, touch=FINGERS, door=KNOB)


def check(cell: DoorCell | None = None, seed=None, c: Clearance | None = None) -> list:
    """``(move, Clearance.at's dict)`` for every move of the task."""
    cell = cell or DoorCell.load()
    c = c or clearance()
    return [(name, follow(c, q, d, k, contact)) for name, q, d, k, contact in moves(cell, seed)]


def search(cell: DoorCell | None = None, tries: int = 60) -> list:
    """Arm shapes for the grip (IK from many seeds): each followed through the whole task, the
    worst clearance of each, best first: ``(clearance, where, grip joints)``."""
    cell = cell or DoorCell.load()
    c, rng = clearance(), np.random.default_rng(1)
    seeds = [task.GRIP_SEED] + [list(rng.uniform(-np.pi, np.pi, 6)) for _ in range(tries)]
    out, seen = [], []
    for seed in seeds:
        try:
            ms = moves(cell, seed)
        except DoorError:
            continue
        grip = ms[3][1][0]
        if any(np.allclose(grip, s, atol=0.1) for s in seen):
            continue
        seen.append(grip)
        worst = min((min(follow(c, q, d, k, ct).values()), name) for name, q, d, k, ct in ms[3:])
        out.append((worst[0][0], f"{worst[1]}: {worst[0][1]}", [round(v, 2) for v in grip]))
    return sorted(out, key=lambda r: -r[0])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mujoco_cell.knob_plan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--search", action="store_true", help="search the arm shape (minutes)")
    args = ap.parse_args(argv)
    if args.search:
        for dist, where, grip in search()[:10]:
            print(f"{dist * 100:5.1f} cm  {grip}  {where}")
        return
    print(f"{'move':22s} {'to the cell':>40s}   {'to itself':>40s}")
    for name, best in check():
        cols = [f"{d * 100:5.1f} cm {who:>32s}" for d, who in (best["cell"], best["arm"])]
        flag = "" if min(best.values())[0] >= CLEAR else "   <-- too close"
        print(f"{name:22s} {cols[0]}   {cols[1]}{flag}")


if __name__ == "__main__":
    main()
