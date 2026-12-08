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
INNER_GRAB = np.array([150.0, 1100.0])  # on the inside, for the door's last part of the swing


def _face(model, grab_mm, side: int, door_deg: float):
    """Point and normal (door frame) of the door's face at ``grab_mm``: the front (``side`` 1) or
    the inside (-1), from three rays cast at the door's mesh (the front curves top to bottom).
    The normal points out of the face."""
    d = mujoco.MjData(model)
    d.qpos[model.joint("door").qposadr[0]] = np.radians(door_deg)
    mujoco.mj_kinematics(model, d)
    p0, r0 = d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()
    hits = []
    for dx, dy in ((0, 0), (0.01, 0), (0, 0.01)):
        start = p0 + r0 @ (np.r_[grab_mm / 1000 + [dx, dy], 0.0] - w.HINGE / 1000
                           + [0, 0, 0.4 * side])  # fmt: skip
        geom = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(model, d, start, -side * r0[:, 2], RAY_GROUPS, 1, -1, geom)
        assert model.geom(geom[0]).name == "door_panel", "the grab point isn't on the door"
        hits.append(r0.T @ (start - side * r0[:, 2] * dist - p0))
    normal = np.cross(hits[1] - hits[0], hits[2] - hits[0]) * side
    return hits[0], normal / np.linalg.norm(normal)


def measure(model) -> dict:
    """The door shut: its frame and hinge axis, the knob's frame, the grab points on the front and
    the inside and the face normals there."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    p0, r0 = d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()
    grab, normal = _face(model, GRAB, 1, 0.0)
    inner, inner_n = _face(model, INNER_GRAB, -1, 90.0)  # open: the cabinet behind it is clear

    r_body, p_body = w.asm_to_world(w.R_ASM_MACHINE, w.MACHINE_IN_ASM)

    def r(a, n: int = 6) -> list:
        return (np.round(np.asarray(a, float), n) + 0.0).tolist()  # + 0.0: no -0.0

    return {
        "source": "mujoco_cell.door_cell: the cell's CAD placed as in the master assembly",
        "hinge": r(p0),
        "door_rot": r(r0),
        "hinge_axis": r(model.joint("door").axis),
        "knob": r(d.body("knob").xpos),
        "knob_rot": r(d.body("knob").xmat.reshape(3, 3)),
        "grab": r(grab),
        "normal": r(normal),
        "inner_grab": r(inner),
        "inner_normal": r(inner_n),
        "cup_length": round(w.TCP_Z, 6),
        "cad": {  # the CAD in models/ (mm), placed: body -> base, door part -> door frame
            "body": "di.monta_02-010_machine_body.stl",
            "door": "di.monta_02-010_machine_door.stl",
            "scale": 0.001,
            "body_rot": r(r_body),  # not the geom's pose: MuJoCo centres its meshes
            "body_pos": r(p_body),
            "door_offset": r(-w.HINGE / 1000),
        },
    }


def main() -> None:
    model, _ = w.build()
    lines = [f'  "{k}": {json.dumps(v)}' for k, v in measure(model).items()]  # a value a line
    CELL_FILE.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"wrote {CELL_FILE}")


if __name__ == "__main__":
    main()
