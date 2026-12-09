"""
The cell as collision shapes in the robot's base frame, for a motion planner (MoveIt): the
cabinet and its door (CAD meshes, the door at any angle, the cabinet wherever it was found),
the table (CAD), floor and base plate, and the tool's shapes on the flange. numpy only: it
runs in the ROS container as on the desk. Everything comes from ``door_cell.json``
(``make door-cell``), the same file the door task plans from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAD_DIR = ROOT / "models"
FLOOR_SIZE = 4.0  # m: the floor as a thin box this wide
FLOOR_THICK = 0.02


def read_stl(path: str | Path) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary STL, in its units."""
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw, np.uint32, 1, 80)[0])
    rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(raw, rec, n, 84)["v"].astype(float)


def indexed(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangle soup (n, 3, 3) as (vertices (m, 3), faces (n, 3)), shared corners merged."""
    verts, faces = np.unique(np.round(tris.reshape(-1, 3), 9), axis=0, return_inverse=True)
    return verts, faces.reshape(-1, 3)


@dataclass
class Mesh:
    vertices: np.ndarray  # (m, 3) m, base frame
    faces: np.ndarray  # (n, 3)


@dataclass
class Box:
    size: np.ndarray  # (3,) m
    pos: np.ndarray  # (3,) centre
    rot: np.ndarray  # (3, 3)


@dataclass
class Cylinder:  # along its z
    radius: float
    length: float
    pos: np.ndarray
    rot: np.ndarray


@dataclass
class CellScene:
    body: tuple[np.ndarray, np.ndarray]  # the cabinet, base frame, where the CAD has it
    door: tuple[np.ndarray, np.ndarray]  # the door with its knob, door frame
    table: tuple[np.ndarray, np.ndarray]  # base frame
    floor_z: float
    base_plate: Box
    tool: dict  # name -> Box | Cylinder, tool0 frame

    @classmethod
    def load(cls, cell_file: str | Path) -> CellScene:
        raw = json.loads(Path(cell_file).read_text())
        cad, scene = raw["cad"], raw["scene"]

        def placed(file, rot, pos, scale=cad["scale"]):
            v, f = indexed(read_stl(CAD_DIR / file) * scale)
            return v @ np.asarray(rot).T + pos, f

        door_v, door_f = indexed(read_stl(CAD_DIR / cad["door"]) * cad["scale"])
        t, bp = scene["table"], scene["base_plate"]
        tool = {}
        for name, s in scene["tool"].items():
            rot = np.asarray(s.get("rot", np.eye(3)), float)
            if "box" in s:
                tool[name] = Box(np.asarray(s["box"]), np.asarray(s["pos"], float), rot)
            else:
                tool[name] = Cylinder(*s["cylinder"], np.asarray(s["pos"], float), rot)
        return cls(
            body=placed(cad["body"], cad["body_rot"], cad["body_pos"]),
            door=(door_v + cad["door_offset"], door_f),
            table=placed(t["file"], t["rot"], t["pos"]),
            floor_z=float(scene["floor_z"]),
            base_plate=Box(np.asarray(bp["box"]), np.asarray(bp["pos"], float), np.eye(3)),
            tool=tool,
        )

    def world(self, cell, cabinet: np.ndarray | None = None, door_deg: float = 0.0) -> dict:
        """
        ``{name: Mesh | Box}`` in the base frame: the cabinet moved by ``cabinet`` (4x4, None:
        where the CAD has it) with its door open ``door_deg``; ``cell`` is the CAD's
        ``DoorCell`` (``cell.moved(cabinet)`` places the door).
        """
        t = np.eye(4) if cabinet is None else np.asarray(cabinet, float)
        v, f = self.body
        p, r = (cell if cabinet is None else cell.moved(t)).door_frame(door_deg)
        dv, df = self.door
        z = self.floor_z - FLOOR_THICK / 2
        return {
            "cabinet": Mesh(v @ t[:3, :3].T + t[:3, 3], f),
            "door": Mesh(dv @ r.T + p, df),
            "table": Mesh(*self.table),
            "floor": Box(
                np.array([FLOOR_SIZE, FLOOR_SIZE, FLOOR_THICK]), np.array([0, 0, z]), np.eye(3)
            ),  # fmt: skip
            "base_plate": self.base_plate,
        }


def padded(shape, pad: float):
    """A ``Box`` or ``Cylinder`` grown by ``pad`` (m) on every side."""
    if isinstance(shape, Box):
        return Box(shape.size + 2 * pad, shape.pos, shape.rot)
    return Cylinder(shape.radius + pad, shape.length + 2 * pad, shape.pos, shape.rot)
