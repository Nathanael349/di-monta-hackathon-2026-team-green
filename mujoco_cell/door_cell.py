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
EDGE_GRAB = np.array([0.605, 1.0, 0.057])  # door frame (m): on the free edge, mid-depth, 24 cm
# below the knob; chosen by mujoco_cell.door_plan's search


def _face(model, p_door, n_door):
    """Point and normal (door frame) of the door's surface at ``p_door``, from three rays cast
    along ``-n_door`` at the door's mesh, the door shut. The normal points out of the door."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    p0, r0 = d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()
    n_door = np.asarray(n_door, float)
    t1 = np.cross(n_door, [0.0, 1.0, 0.0])
    t1 = t1 / np.linalg.norm(t1) if np.linalg.norm(t1) > 0.1 else np.array([1.0, 0.0, 0.0])
    hits = []
    for o in (np.zeros(3), 0.01 * t1, 0.01 * np.cross(n_door, t1)):
        start = p0 + r0 @ (p_door + o + 0.3 * n_door)
        geom = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(model, d, start, -(r0 @ n_door), RAY_GROUPS, 1, -1, geom)
        assert model.geom(geom[0]).name == "door_panel", "the grab point isn't on the door"
        hits.append(r0.T @ (start - (r0 @ n_door) * dist - p0))
    normal = np.cross(hits[1] - hits[0], hits[2] - hits[0])
    normal *= np.sign(normal @ n_door)
    return hits[0], normal / np.linalg.norm(normal)


def measure(model) -> dict:
    """The door shut: its frame and hinge axis, the knob's frame, the grab point on the door's
    free edge and the edge's normal there."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    p0, r0 = d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()
    grab, normal = _face(model, EDGE_GRAB, [1.0, 0.0, 0.0])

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
        "cup_length": round(w.TCP_Z, 6),
        "cad": {  # the CAD in models/ (mm), placed: body -> base, door part -> door frame
            "body": "di.monta_02-010_machine_body.stl",
            "door": "di.monta_02-010_machine_door.stl",
            "scale": 0.001,
            "body_rot": r(r_body),  # not the geom's pose: MuJoCo centres its meshes
            "body_pos": r(p_body),
            "door_offset": r(-w.HINGE / 1000),
        },
        "scene": _scene(r),
    }


def _scene(r) -> dict:
    """The rest of the cell, for a planner's collision scene (MoveIt): the table (CAD), floor
    and base plate in the base frame; the tool's shapes on the flange (tool0 frame): cylinders
    (radius, length) along z and the D455's box, each with its centre."""
    r_table, p_table = w.asm_to_world(np.eye(3), np.zeros(3))
    plate = w.BASE_PLATE / 1000
    t = w.hand_eye()
    r_cam = t[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # as world.build places the D455's box
    fp, ecbpi = w.FLANGE_PLATE, w.ECBPI_L
    return {
        "table": {"file": "di.monta_02-002-Robot_Mount_Table.stl", "rot": r(r_table),
                  "pos": r(p_table)},
        "floor_z": round(w.FLOOR, 6),
        "base_plate": {"box": r([0.2, 0.2, plate]), "pos": r([0, 0, -plate / 2])},
        "tool": {
            "flange_plate": {"cylinder": r([0.035, fp]), "pos": r([0, 0, fp / 2])},
            "ecbpi": {"cylinder": r([w.ECBPI_D / 2, ecbpi]), "pos": r([0, 0, fp + ecbpi / 2])},
            "cup": {"cylinder": r([w.CUP_D / 2, w.CUP_L]), "pos": r([0, 0, w.TCP_Z - w.CUP_L / 2])},
            "d455": {"box": r(w.CAMERA_BOX), "rot": r(r_cam),
                     "pos": r(t[:3, 3] + r_cam @ [0, 0, w.CAMERA_BOX[2] / 2])},
        },
    }  # fmt: skip


def main() -> None:
    model, _ = w.build()
    lines = [f'  "{k}": {json.dumps(v)}' for k, v in measure(model).items()]  # a value a line
    CELL_FILE.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"wrote {CELL_FILE}")


if __name__ == "__main__":
    main()
