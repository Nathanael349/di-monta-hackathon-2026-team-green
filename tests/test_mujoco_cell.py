"""The MuJoCo cell: agrees with our kinematics and camera; obeys the server's rules."""

import json
import threading
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="`make install-sim`")
from mujoco_cell import world as w  # noqa: E402
from mujoco_cell.server import MujocoHardware, serve  # noqa: E402
from team_solution.geometry import fk_matrix  # noqa: E402
from team_solution.hw_client import HardwareClient, HardwareError  # noqa: E402

if not w.ARM_XML.exists():
    pytest.skip("needs `make mujoco-model`", allow_module_level=True)


def test_world_frame_is_the_controllers_base_frame():
    model, data = w.build()
    for q in np.random.default_rng(0).uniform(-3, 3, (20, 6)):
        data.qpos[w.arm_qpos_index(model)] = q
        mujoco.mj_kinematics(model, data)
        t = fk_matrix(q)
        assert np.allclose(data.body("tool0").xpos, t[:3, 3], atol=1e-5)
        assert np.allclose(data.body("tool0").xmat.reshape(3, 3), t[:3, :3], atol=1e-5)


def test_tcp_is_at_the_suction_cup():
    model, data = w.build()
    mujoco.mj_kinematics(model, data)
    tip = fk_matrix(w.HOME) @ [0, 0, w.TCP_Z, 1]
    assert np.allclose(data.site("tcp").xpos, tip[:3], atol=1e-6)


def test_cell_cad_sits_where_the_master_assembly_has_it():
    trimesh = pytest.importorskip("trimesh")
    from scipy.spatial import cKDTree

    asm = trimesh.load(w.CAD / "di.monta_Master_Assembly.stl").vertices  # mm, y up
    tree = cKDTree((asm - w.BASE_IN_ASM) @ w.R_WORLD_ASM.T / 1000)
    model, data = w.build()
    for name in ("table", "machine", "door_panel"):
        g = model.geom(name)
        mesh = model.mesh(g.dataid[0])
        a, n = mesh.vertadr[0], mesh.vertnum[0]
        v = model.mesh_vert[a : a + n] @ data.geom(name).xmat.reshape(3, 3).T + data.geom(name).xpos
        assert np.median(tree.query(v)[0]) < 0.003, name
    assert data.body("door").xpos[0] > 0  # hinge on the left, seen from the robot (it faces -y)


def test_camera_projects_like_the_calibrated_d455():
    from scipy import ndimage

    q = [0.3, -1.2, 1.6, -1.9, -1.57, 0.4]
    t_base_cam = fk_matrix(q) @ w.hand_eye()
    pts = [(-0.15, -0.08, 0.7), (0.2, 0.1, 0.6), (0.35, -0.15, 0.9)]  # OpenCV camera frame
    model, data = w.build(markers=[(t_base_cam @ np.r_[p, 1])[:3] for p in pts])
    data.qpos[w.arm_qpos_index(model)] = q
    mujoco.mj_forward(model, data)
    i = w.INTRINSICS
    try:
        renderer = mujoco.Renderer(model, i["height"], i["width"])
    except Exception as err:  # no OpenGL here
        pytest.skip(f"cannot render: {err}")
    renderer.update_scene(data, "d455")
    img = renderer.render().astype(int)
    mask = (img[:, :, 0] - img[:, :, 1] > 100) & (img[:, :, 2] < 120)
    labels, n = ndimage.label(mask)
    found = [(c[1], c[0]) for c in ndimage.center_of_mass(mask, labels, range(1, n + 1))]
    for x, y, z in pts:
        u, v = i["fx"] * x / z + i["cx"], i["fy"] * y / z + i["cy"]
        assert min(np.hypot(fu - u, fv - v) for fu, fv in found) < 1.0


@pytest.fixture
def cell():
    """MujocoHardware with its loop in a thread and the HTTP server on a free port."""
    model, data = w.build()
    hw = MujocoHardware(model, data)
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)
    yield hw, HardwareClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=30)
    server.shutdown()
    stop.set()
    loop.join(5)


def test_motions_take_their_time_and_arrive(cell):
    hw, client = cell
    goal = [0.4, -1.4, 1.5, -1.6, -1.57, 0.2]
    t = time.monotonic()
    result = client.move_joints(goal, speed=1.0)
    assert result["status"] == "arrived" and time.monotonic() - t >= 0.8 * result["duration_s"]
    assert np.allclose(client.joints(), goal) and client.state()["backend"] == "mujoco"
    q0, q1 = client.joints(), list(goal)
    q1[0] -= 0.3
    assert client.run_trajectory([0.0, 1.0], [q0, q1])["status"] == "arrived"
    assert np.allclose(client.joints(), q1)


def test_refuses_like_the_server(cell):
    hw, client = cell
    q = client.joints()
    far = list(q)
    far[0] += 0.5
    with pytest.raises(HardwareError, match="away from the robot"):
        client.run_trajectory([0.0, 1.0], [far, q])
    mover = threading.Thread(target=client.move_joints, args=(far,), kwargs={"speed": 0.2})
    mover.start()
    time.sleep(0.3)
    with pytest.raises(HardwareError) as busy:
        client.move_joints(q)
    assert busy.value.status == 409
    client.stop()
    mover.join(10)
    assert hw.last_result["status"] == "stopped" and 0 < client.joints()[0] - q[0] < 0.5


def test_suction_and_camera(cell):
    hw, client = cell
    assert client.gripper("close")["status"] == "done"
    assert client.state()["digital_outputs"] & (1 << 16)  # tool output 0: vacuum on
    client.gripper("open")
    assert not client.state()["digital_outputs"] & (1 << 16)
    try:
        frame = client.rgbd()
    except HardwareError as err:
        pytest.skip(f"cannot render: {err.detail}")
    assert frame["color"].shape == (720, 1280, 3) and frame["depth"].dtype == np.uint16
    assert frame["intrinsics"]["fx"] == w.INTRINSICS["fx"] and frame["extrinsics"] is not None


def _settle(model, data, latch, seconds, torque=0.0):
    door = model.joint("door").dofadr[0]
    for _ in range(round(seconds / model.opt.timestep)):
        data.qfrc_applied[door] = torque
        mujoco.mj_step(model, data)
        latch.step(data)
    return np.degrees(data.qpos[latch.door])


def test_door_is_latched_pops_ajar_when_the_knob_turns_and_latches_when_shut():
    model, data = w.build()
    latch = w.Latch(model)
    assert _settle(model, data, latch, 1.0, torque=50) < 0.5  # pulled hard, locked
    data.qpos[latch.knob] = w.KNOB_UNLOCK + 0.01  # the top of the knob pushed in
    _settle(model, data, latch, 0.01)
    assert not latch.locked(data)
    assert abs(_settle(model, data, latch, 2.0) - np.degrees(w.DOOR_POP)) < 2  # the spring
    assert _settle(model, data, latch, 1.0, torque=50) > 10  # opens
    _settle(model, data, latch, 3.0, torque=-50)  # pushed shut
    assert latch.locked(data)
    assert _settle(model, data, latch, 1.0, torque=50) < 0.5


def test_suction_grips_the_door_only_within_reach():
    model, data = w.build()
    assert not w.suction(model, data, True)  # at home: nothing near the cup
    assert not data.eq_active[model.equality("suction").id]


def test_door_cell_file_matches_the_model():
    import mujoco

    from mujoco_cell.door_cell import measure
    from team_solution.door import CELL_FILE, DoorCell

    model, _ = w.build()
    measured, filed = measure(model), json.loads(CELL_FILE.read_text())
    for k, v in measured.items():  # `make door-cell` writes it anew
        assert np.allclose(filed[k], v, atol=1e-5) if k != "source" else True, k
    door = DoorCell.load()
    data = mujoco.MjData(model)
    for deg in (0, 10, 80):  # its hinge turns the door as the model's does
        data.qpos[model.joint("door").qposadr[0]] = np.radians(deg)
        mujoco.mj_kinematics(model, data)
        p, r = door.door_frame(deg)
        assert np.allclose(p, data.body("door").xpos)
        assert np.allclose(r, data.body("door").xmat.reshape(3, 3))


class _Robot(HardwareClient):
    """The robot's server: it doesn't know the door."""

    def state(self) -> dict:
        s = super().state()
        s.pop("door")
        return s


@pytest.mark.parametrize("measured", [True, False], ids=["door-measured", "door-unmeasured"])
def test_door_task_pushes_the_knob_and_swings_the_door_open_over_http(cell, measured):
    from team_solution.door import HOME, OPEN_DEG, DoorCell, open_door

    hw, client = cell
    hw.rate = 6.0
    if not measured:
        client = _Robot(client.url, timeout=30)
    open_door(client, DoorCell.load())
    door = hw.door()
    assert abs(door["deg"] - OPEN_DEG) < 3 and not door["gripped"]
    assert np.allclose(hw.joints(), HOME, atol=1e-6)
