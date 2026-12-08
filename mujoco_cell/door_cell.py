"""
Measure the door and the knob in the cell's CAD and write them, in the robot's base frame, to
``team_solution/door_cell.json``: what ``team_solution.door`` plans from, in the simulation and
on the robot.

    python -m mujoco_cell.door_cell      (make door-cell)

Run it again when the CAD, the hinge or the knob in ``world.py`` changes; a test checks that the
file matches the model.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from mujoco_cell import world as w
from team_solution.door import CELL_FILE

RAY_GROUPS = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # the cell's CAD only
GRAB = np.array([200.0, 1100.0])  # door part (mm): x towards the knob, y up; a flat spot


def measure(model) -> dict:
    """The door shut: its frame and hinge axis, the knob's frame, and the grab point and the face
    normal there (from rays cast at the door's mesh; the face curves top to bottom)."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    p0, r0 = d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()
    hits = []
    for dx, dy in ((0, 0), (0.01, 0), (0, 0.01)):
        start = p0 + r0 @ (np.r_[GRAB / 1000 + [dx, dy], 0.4] - w.HINGE / 1000)
        geom = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(model, d, start, -r0[:, 2], RAY_GROUPS, 1, -1, geom)
        assert model.geom(geom[0]).name == "door_panel", "the grab point isn't on the door's face"
        hits.append(r0.T @ (start - r0[:, 2] * dist - p0))
    normal = np.cross(hits[1] - hits[0], hits[2] - hits[0])

    def r(a, n: int = 6) -> list:
        return (np.round(np.asarray(a, float), n) + 0.0).tolist()  # + 0.0: no -0.0

    return {
        "source": "mujoco_cell.door_cell: the cell's CAD placed as in the master assembly",
        "hinge": r(p0),
        "door_rot": r(r0),
        "hinge_axis": r(model.joint("door").axis),
        "knob": r(d.body("knob").xpos),
        "knob_rot": r(d.body("knob").xmat.reshape(3, 3)),
        "grab": r(hits[0]),
        "normal": r(normal / np.linalg.norm(normal)),
        "cup_length": round(w.TCP_Z, 6),
        "pop_deg": round(float(np.degrees(w.DOOR_POP)), 3),
    }


def main() -> None:
    model, _ = w.build()
    lines = [f'  "{k}": {json.dumps(v)}' for k, v in measure(model).items()]  # a value a line
    CELL_FILE.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"wrote {CELL_FILE}")


if __name__ == "__main__":
    main()
