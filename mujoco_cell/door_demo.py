"""
Open the cabinet door in the MuJoCo cell, from the simulated truth (no camera): push the top of
the knob back along the door's side (it turns about its stem) to release the latch, grip the
door's front with the suction cup and swing it open.

    python -m mujoco_cell.door_demo          watch it in the window (`make mujoco-door`)
    python -m mujoco_cell.door_demo --headless

It drives the cell through the hardware server's calls (move_joints, move_path, gripper), so the
same moves would go to the robot. The targets come from the model, not from measurement: on the
real cell they have to come from the camera.
"""

from __future__ import annotations

import argparse
import threading

import mujoco
import numpy as np

from mujoco_cell import world as w
from team_solution.geometry import ik, matrix_to_posture

SPEED, SLOW = 0.6, 0.15  # rad/s: free moves, moves in contact
OPEN_DEG = 80.0
KNOB_PUSH = 0.006  # m the cup pushes the knob's top back
KNOB_TILT = np.radians(30)  # the cup turned away from the door, which it would hit
FOLD = [-2.0, 2.8, -0.8, -np.pi / 2, 0.0]  # joints 2-6: the arm within 0.4 m of its axis
RAY_GROUPS = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # the cell's CAD only
GRAB = np.array([200.0, 1100.0])  # door part (mm): x towards the knob, y up; a flat spot


def _pose(tip, z_axis, x_hint) -> np.ndarray:
    """Flange pose (4x4) that puts the cup's tip at ``tip``, pointing along ``z_axis``."""
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = np.asarray(tip) - w.TCP_Z * z
    return t


def _ik(poses, seed) -> list[list[float]]:
    out = []
    for t in poses:
        q = ik(matrix_to_posture(t), seed)
        if q is None:
            raise RuntimeError(f"no IK solution for the cup at {np.round(t[:3, 3], 3)}")
        q = np.asarray(seed) + (np.asarray(q) - seed + np.pi) % (2 * np.pi) - np.pi  # nearest turn
        out.append(seed := [float(v) for v in q])
    return out


def _door_frame(model, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Door body pose (position, rotation) with the door at ``deg``: the model's kinematics."""
    d = mujoco.MjData(model)
    d.qpos[model.joint("door").qposadr[0]] = np.radians(deg)
    mujoco.mj_kinematics(model, d)
    return d.body("door").xpos.copy(), d.body("door").xmat.reshape(3, 3).copy()


def plan_knob(model) -> list[list[float]]:
    """Joints to approach the knob, touch it, turn it (top pushed back), clear the door."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    k_pos, k_rot = d.body("knob").xpos, d.body("knob").xmat.reshape(3, 3)
    # knob frame: x out of the door's side, y up, z out of the front. The cup meets the front edge
    # of the plate's upper half and pushes it back, along the door's side (tangentially)
    face = k_pos + k_rot @ [0.005, 0.033, 0.0125]  # high: the lever is the cup's lowest point
    push = -k_rot[:, 2]
    axis = np.cos(KNOB_TILT) * push - np.sin(KNOB_TILT) * k_rot[:, 0]
    side = [1, 0, 0]  # the camera on the far side from the door
    poses = [_pose(face - axis * s, axis, side) for s in (0.10, 0.003)]  # approach, touch
    poses.append(_pose(face + push * KNOB_PUSH, axis, side))
    # clear of the door's edge, which comes forward when the door pops open: out and towards us
    poses.append(_pose(face + k_rot @ [0.15, 0, 0.3], axis, side))
    return _ik(poses, [0.77, -0.77, 1.38, -3.75, -0.25, 3.14])


def plan_door(model, start_deg: float, seed) -> dict:
    """
    Joints to grip the door at ``start_deg`` and swing it to ``OPEN_DEG``: a point on the door's
    front, its face normal there (the face curves top to bottom), both from rays cast at the
    model's door and kept in the door's frame, then one cup pose per 2 deg of the swing.
    """
    d = mujoco.MjData(model)
    p0, r0 = _door_frame(model, 0)
    mujoco.mj_kinematics(model, d)
    hits = []
    for dx, dy in ((0, 0), (0.01, 0), (0, 0.01)):
        start = p0 + r0 @ (np.r_[GRAB / 1000 + [dx, dy], 0.4] - w.HINGE / 1000)
        geom = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(model, d, start, -r0[:, 2], RAY_GROUPS, 1, -1, geom)
        assert model.geom(geom[0]).name == "door_panel", "the grab point isn't on the door's face"
        hits.append(r0.T @ (start - r0[:, 2] * dist - p0))
    grab = hits[0]
    normal = np.cross(hits[1] - grab, hits[2] - grab)
    normal /= np.linalg.norm(normal)  # out of the front
    up = [0, 0, 1]

    def on_door(deg: float, off: float, shift=(0, 0, 0)) -> np.ndarray:
        p, r = _door_frame(model, deg)
        return _pose(p + r @ (grab + normal * off) + shift, -(r @ normal), up)

    angles = np.r_[np.arange(start_deg, OPEN_DEG, 2.0), OPEN_DEG]
    swing = [on_door(deg, 0.002) for deg in angles]
    q = _ik([on_door(start_deg, 0.25), on_door(start_deg, 0.05), *swing], seed)
    leave = _ik([on_door(OPEN_DEG, 0.12), on_door(OPEN_DEG, 0.4, (0, 0.2, 0.2))], q[-1])
    return {"approach": q[:2], "swing": q[2:], "leave": leave}


def open_door(hw, log=print) -> dict:
    """Run the demo on a ``MujocoHardware`` whose loop is running. Returns the door's state."""
    knob = plan_knob(hw.model)
    log(f"door: {hw.door()}")
    log("to the knob")
    hw.move_joints(knob[0], speed=SPEED)
    log("turn the knob: push its top back")
    hw.move_path(knob[1:3], speed=SLOW)
    log(f"door: {hw.door()}")
    hw.move_path([knob[1], knob[0], knob[3]], speed=SLOW)  # back off; the door pops ajar
    door = hw.door()
    if door["locked"]:
        raise RuntimeError("the latch didn't release")
    log(f"door: {door}")
    q = plan_door(hw.model, door["deg"], knob[3])  # where the door is now (the simulated truth)
    log("to the door")
    hw.move_joints(q["approach"][0], speed=SPEED)
    hw.move_path([q["approach"][1], q["swing"][0]], speed=SLOW)
    hw.gripper("close")
    if not hw.door()["gripped"]:
        raise RuntimeError("the cup didn't grip the door")
    log(f"swing it open to {OPEN_DEG:g} deg")
    hw.move_path(q["swing"][1:], speed=SLOW)
    log(f"door: {hw.door()}, let go")
    hw.gripper("open")
    hw.move_path(q["leave"], speed=SLOW)
    log("fold in, turn past the open door, home")
    pan = hw.joints()[0]
    hw.move_path([[pan, *FOLD], [0.0, *FOLD], w.HOME], speed=SPEED)
    state = hw.door()
    log(f"door: {state}")
    return state


def main(argv: list[str] | None = None) -> None:
    from mujoco_cell.server import MujocoHardware

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    args = ap.parse_args(argv)
    model, data = w.build()
    hw = MujocoHardware(model, data)
    hw.rate = args.rate
    done = threading.Event()

    def run() -> None:
        try:
            hw.running.wait()
            open_door(hw, log=lambda m: print(m, flush=True))
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    if args.headless:
        hw.loop(until=done)
    else:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            hw.loop(viewer)


if __name__ == "__main__":
    main()
