"""
Open the cabinet door in the MuJoCo cell, from the simulated truth (no camera): push the top of
the knob in to release the latch, grip the door with the suction cup and swing it open.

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
KNOB_PUSH = 0.003  # m past the plate's face
FOLD = [-2.0, 2.8, -0.8, -np.pi / 2, 0.0]  # joints 2-6: the arm within 0.4 m of its axis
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


def plan(model) -> dict:
    """Joint waypoints for each stage, from the model's ground truth."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    # knob: its plate faces knob -x; the top half is +y from the pivot
    k_pos, k_rot = d.body("knob").xpos, d.body("knob").xmat.reshape(3, 3)
    face = k_pos + k_rot @ [0.010, 0.026, 0]  # 10 mm plate, cup centred on the upper half
    push = -k_rot[:, 0]  # into the plate
    up = [0, 0, 1]
    side = [0, -1, 0]  # the camera away from the door; the knob is at the edge of the reach
    knob = [_pose(face - push * s, push, side) for s in (0.04, 0.003)]
    knob.append(_pose(face + push * KNOB_PUSH, push, side))
    # door: a point on its front face, found by casting a ray at it from the robot's side
    p0, r0 = _door_frame(model, 0)
    hinge_part = w.HINGE / 1000
    grab_door = np.r_[GRAB / 1000, w.HINGE[2] / 1000] - hinge_part  # door frame, on the face
    target = p0 + r0 @ grab_door
    geom = np.zeros(1, np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    normal = r0[:, 2]  # door part +z: out of the front
    dist = mujoco.mj_ray(model, d, target + normal * 0.3, -normal, groups, 1, -1, geom)
    assert model.geom(geom[0]).name == "door_panel", "the grab point isn't on the door's face"
    grab_door += r0.T @ (normal * (0.3 - dist))  # onto the surface
    swing = []
    for deg in np.r_[np.arange(0, OPEN_DEG, 2.0), OPEN_DEG]:
        p, r = _door_frame(model, deg)
        n = r[:, 2]
        swing.append(_pose(p + r @ grab_door + n * 0.002, -n, up))
    p, r = _door_frame(model, 0)
    approach = _pose(p + r @ grab_door + r[:, 2] * 0.12, -r[:, 2], up)
    p, r = _door_frame(model, OPEN_DEG)
    leave = _pose(p + r @ grab_door + r[:, 2] * 0.12, -r[:, 2], up)
    clear = _pose(p + r @ grab_door + r[:, 2] * 0.4 + [0, 0.2, 0.2], -r[:, 2], up)  # door behind

    seed = [0.87, -0.17, 0.13, -3.1, 0.7, 0.0]
    q_knob = _ik(knob, seed)
    q_swing = _ik([approach, *swing], q_knob[0])
    q_leave = _ik([leave, clear], q_swing[-1])
    return {"knob": q_knob, "approach": q_swing[0], "swing": q_swing[1:], "leave": q_leave}


def open_door(hw, log=print) -> dict:
    """Run the demo on a ``MujocoHardware`` whose loop is running. Returns the door's state."""
    q = plan(hw.model)
    log(f"door: {hw.door()}")
    log("to the knob")
    hw.move_joints(q["knob"][0], speed=SPEED)
    log("push the top of the knob")
    hw.move_path(q["knob"][1:], speed=SLOW)
    log(f"door: {hw.door()}")
    hw.move_path([q["knob"][1], q["knob"][0]], speed=SLOW)
    if hw.door()["locked"]:
        raise RuntimeError("the latch didn't release")
    log("to the door")
    hw.move_joints(q["approach"], speed=SPEED)
    hw.move_path([q["swing"][0]], speed=SLOW)
    hw.gripper("close")
    if not hw.door()["gripped"]:
        raise RuntimeError("the cup didn't grip the door")
    log(f"swing it open to {OPEN_DEG:g} deg")
    hw.move_path(q["swing"][1:], speed=SLOW)
    hw.gripper("open")
    hw.move_path(q["leave"], speed=SLOW)
    log(f"door: {hw.door()}")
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
