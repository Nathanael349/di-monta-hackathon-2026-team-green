"""The MuJoCo cell: agrees with our kinematics and camera; obeys the server's rules."""

import json
import threading
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="`make install-sim`")
from mujoco_cell import world as w  # noqa: E402
from mujoco_cell.server import MujocoHardware, serve  # noqa: E402
from team_solution.geometry import fk_matrix, rotvec_to_matrix  # noqa: E402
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

    def same(a, b, key=""):  # `make door-cell` writes it anew
        if isinstance(a, dict):
            assert a.keys() == b.keys(), key
            for k in a:
                same(a[k], b[k], f"{key}.{k}")
        else:
            assert a == b if isinstance(a, str) else np.allclose(a, b, atol=1e-5), key

    same(measured, filed)
    door = DoorCell.load()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    t0 = data.body("tool0")
    for name, shape in filed["scene"]["tool"].items():  # the tool's shapes, as the model's
        g = data.geom("d455_body" if name == "d455" else name)
        assert np.allclose(t0.xmat.reshape(3, 3).T @ (g.xpos - t0.xpos), shape["pos"], atol=1e-5), (
            name
        )
        size = model.geom("d455_body" if name == "d455" else name).size
        want = (
            np.array(shape["box"]) / 2
            if "box" in shape
            else [shape["cylinder"][0], shape["cylinder"][1] / 2]
        )
        assert np.allclose(size[: len(want)], want), name
    for deg in (0, 10, 80):  # its hinge turns the door as the model's does
        data.qpos[model.joint("door").qposadr[0]] = np.radians(deg)
        mujoco.mj_kinematics(model, data)
        p, r = door.door_frame(deg)
        assert np.allclose(p, data.body("door").xpos)
        assert np.allclose(r, data.body("door").xmat.reshape(3, 3))


def _render(model, data, joints, noise=0.0) -> dict:
    """What hw.rgbd() returns, from ``joints``, without the server."""
    import mujoco

    from team_solution.geometry import fk

    data.qpos[w.arm_qpos_index(model)] = joints
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, w.INTRINSICS["height"], w.INTRINSICS["width"]) as r:
        r.enable_depth_rendering()
        r.update_scene(data, "d455")
        z = r.render().copy()
    z += np.random.default_rng(0).normal(0, 1, z.shape) * noise * z**2
    depth = np.where((z > 0.4) & (z < 6), z * 1000, 0).astype(np.uint16)
    return {"depth": depth, "depth_scale": 0.001, "intrinsics": w.INTRINSICS,
            "camera_mount": "wrist", "extrinsics": w.hand_eye().tolist(),
            "flange_posture": fk(joints)}  # fmt: skip


def test_icp_finds_the_moved_cabinet_and_the_doors_angle():
    from team_solution import cabinet
    from team_solution.door import CELL_FILE, KNOB_SEED, DoorCell, _ik
    from team_solution.perceive import FAR_VIEW, _look_at

    truth = w.cabinet_offset(0.08, -0.05, 4.0)
    model, data = w.build(door_deg=9, cabinet=truth)
    cell, cad, t_fc = DoorCell.load(), cabinet.CabinetCad.load(CELL_FILE), w.hand_eye()
    target = cell.door_point(cabinet.DOOR_MIDDLE)  # where the CAD has it: 8 cm and 4 deg off
    q = _ik([_look_at(target + FAR_VIEW, target, t_fc)], KNOB_SEED)[0]
    cloud = cabinet.depth_cloud(_render(model, data, q, noise=0.004))
    deg, _ = cabinet.fit_door_angle(cloud, cad, cell.moved(truth))
    assert abs(deg - 9) < 0.5
    data.qpos[model.joint("door").qposadr[0]] = 0
    t, _, _ = cabinet.fit_cabinet(cabinet.depth_cloud(_render(model, data, q, 0.004)), cad, cell)
    err = np.linalg.norm(cell.moved(t).knob - cell.moved(truth).knob)
    turn = np.degrees(np.arccos((np.trace(t[:3, :3].T @ truth[:3, :3]) - 1) / 2))
    assert err < 0.005 and turn < 0.2, (err, turn)


LEANING = (0.05, -0.05, -3.0, 2.0, -4.0)  # world.cabinet_offset: a corner of the checked range


@pytest.mark.parametrize(
    "pop, cabinet",
    [(3, None), (10, None), (14, None), (10, (0, 0, 0, -4.0, 0)), (14, LEANING)],
    ids=["pop-3", "pop-10", "pop-14", "leaning-towards", "moved-turned-leaning"],
)
def test_door_plan_keeps_clear_of_the_cell_and_of_itself(pop, cabinet):
    """Every stage, followed as the server moves it; the cup alone may touch the knob and door.
    A cabinet away from the CAD: the plan pinned to the CAD's, the cell built with it there."""
    from mujoco_cell.door_plan import CLEAR, check

    t = None if cabinet is None else w.cabinet_offset(*cabinet)
    for name, best in check(pop, t):
        for kind, (dist, who) in best.items():
            assert dist >= CLEAR, f"{name}: {dist * 100:.1f} cm to {kind}, {who}"


def test_cabinet_shift_reads_back_the_offset_and_the_guard_keeps_to_the_checked_range():
    from team_solution.door import (
        CHECKED,
        DoorCell,
        DoorError,
        cabinet_offset,
        cabinet_shift,
        check_range,
    )

    cell, args = DoorCell.load(), (0.03, -0.02, 2.0, -3.0, 1.5)
    shift = cabinet_shift(cell, w.cabinet_offset(*args))
    got = [shift[k] for k in ("dx_m", "dy_m", "turn_deg", "lean_away_deg", "lean_x_deg")]
    assert np.allclose(got, args, atol=1e-9) and abs(shift["up_m"]) < 1e-9
    assert np.allclose(cabinet_offset(cell, *args), w.cabinet_offset(*args))  # no MuJoCo: ROS
    check_range(cell, w.cabinet_offset(*LEANING))
    away = CHECKED["lean_away_deg"][1] + 1
    with pytest.raises(DoorError, match="lean_away_deg"):
        check_range(cell, w.cabinet_offset(lean_away_deg=away))


class _Robot(HardwareClient):
    """The robot's server: it doesn't know the door."""

    def state(self) -> dict:
        s = super().state()
        s.pop("door")
        return s


class _Planner:
    """A stand-in for MoveIt (team_green_ros.moveit_planner): straight in joint space."""

    def __init__(self) -> None:
        self.placed, self.plans = [], []

    def place(self, cell, cabinet) -> None:
        self.placed.append(cabinet)

    def plan(self, start, goal, door_deg, speed):
        self.plans.append((list(goal), door_deg))
        t = 1.5 * np.abs(np.subtract(goal, start)).max() / speed
        s = np.linspace(0, 1, 20)
        return list(s * t), [list((1 - a) * np.asarray(start) + a * np.asarray(goal)) for a in s]


@pytest.mark.parametrize(
    "robot, cabinet, planner",
    [(False, None, False), (True, None, False), (False, LEANING, False), (False, None, True)],
    ids=["sim-latch-at-90", "robot-no-door-state", "sim-cabinet-moved-and-leaning", "planner"],
)
def test_door_task_pushes_the_knob_and_opens_the_door_in_one_grip(robot, cabinet, planner):
    """Over HTTP: the door's angle is the truth, or assumed (robot). The cabinet where the CAD
    has it, or moved and leaning (as perception would find it), the plan pinned to the CAD's."""
    from team_solution.door import HOME, MAX_OPEN, DoorCell, open_door, sim_latched

    t = None if cabinet is None else w.cabinet_offset(*cabinet)
    model, data = w.build(cabinet=t)
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    grips, let_go = [], []  # the door's true angle as the cup lets go
    try:
        client = (_Robot if robot else HardwareClient)(url, timeout=60)
        gripper = client.gripper

        def grip(action, **k):
            grips.append(action)
            if action == "open":
                let_go.append(hw.door()["deg"])
            return gripper(action, **k)

        client.gripper = grip
        plans = _Planner() if planner else None
        out = open_door(client, DoorCell.load(), cabinet=t, latched=sim_latched(90.0),
                        planner=plans)  # fmt: skip
    finally:
        server.shutdown()
        stop.set()
        loop.join(5)
    door = hw.door()
    assert grips == ["close", "open"]  # one grip
    if robot:  # assumed to pop 10 deg; nothing says it latched: opened all the way
        assert out["pop_deg"] == 10 and out["open_deg"] == MAX_OPEN
        assert let_go[0] > MAX_OPEN - 2
    else:
        # upright it pops about 8.5 deg; leaning away, its weight holds it back (about 3.5)
        assert 7 < out["pop_deg"] < 11 if cabinet is None else 3 <= out["pop_deg"] < 7
        assert 89.5 <= let_go[0] < 95 and abs(let_go[0] - out["open_deg"]) < 2  # latched
    # upright, the hinge's friction holds it open; leaning away, it swings back: the simulation
    # has no floor latch. The stand-in planner's straight line home sweeps it open further
    if cabinet is None and not planner:
        assert abs(door["deg"] - let_go[0]) < 2
    assert not door["gripped"]
    assert np.allclose(hw.joints(), HOME, atol=1e-6)
    if planner:  # the free moves, planned: to the knob, to the door's edge, home (not the first:
        goals = [g for g, _ in plans.plans]  # already there); the contact moves aren't
        assert plans.placed == [None] and len(goals) == 3 and np.allclose(goals[-1], HOME)
        assert [round(d) for _, d in plans.plans] == [0, round(out["pop_deg"]), 92]


def test_door_task_stops_before_moving_for_a_cabinet_outside_the_checked_range():
    from team_solution.door import CHECKED, HOME, DoorCell, DoorError, open_door

    class Arm:
        def __init__(self) -> None:
            self.moves: list = []

        def move_joints(self, joints, **k):
            self.moves.append(joints)
            return {"status": "arrived"}

        def state(self) -> dict:
            return {}  # the robot's server: no door

    arm, far = Arm(), w.cabinet_offset(dx=CHECKED["dx_m"][1] + 0.02)
    with pytest.raises(DoorError, match="dx_m"):
        open_door(arm, DoorCell.load(), cabinet=far)
    assert arm.moves == [HOME]  # home only, from where it was


def test_locate_finds_the_cabinet_from_a_teleop_pose_and_pushes_the_knob(tmp_path, monkeypatch):
    """team_solution.locate on the cell over HTTP, the cabinet moved: from a pose the arm was
    left at, the fit, the refit from close, the push; then the recorded frames replayed."""
    from mujoco_cell.door_plan import CLEAR, Clearance
    from team_solution import locate
    from team_solution.door import HOME, DoorCell, plan_push
    from team_solution.perceive import _far_view

    truth = w.cabinet_offset(0.03, -0.02, 2.0)
    model, data = w.build(cabinet=truth)
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    cell = DoorCell.load()
    monkeypatch.setattr("builtins.input", lambda prompt="": "")  # Enter at every question
    try:
        client = HardwareClient(url, timeout=60)
        client.move_joints(_far_view(cell, w.hand_eye()), speed=0.6)  # where teleop left it
        out = tmp_path / "run"
        code = locate.main(["--url", url, "--push", "--scale", "1", "--record", "--frames", "1",
                            "--out", str(out)])  # fmt: skip
    finally:
        server.shutdown()
        stop.set()
        loop.join(5)
    assert code == 0
    fit = json.loads((out / "fit.json").read_text())
    knob = np.array(fit["near"]["knob"])
    assert np.linalg.norm(knob - cell.moved(truth).knob) < 0.005, knob
    assert not fit["near"]["accepted"]  # within the checked range
    assert fit["far"]["overlay_agree"] > 0.8 and fit["near"]["overlay_agree"] > 0.8
    assert hw.door()["deg"] > 3 and not hw.door()["locked"]  # pushed: popped
    assert np.allclose(hw.joints(), HOME, atol=1e-6)
    assert (out / "overlay_far.png").exists() and (out / "overlay_near.png").exists()
    # the way back home after the push keeps clear, the door ajar
    push = plan_push(cell, cabinet=truth)
    c = Clearance(w.build(cabinet=truth)[0])
    best = c.stage(push[-1].waypoints[-1], locate.back_home(push))
    assert min(best.values())[0] >= CLEAR, best
    # at the desk: the recorded frames give the same fit
    assert locate.main(["--replay", str(out / "far"), "--out", str(tmp_path / "desk")]) == 0
    again = json.loads((tmp_path / "desk" / "fit.json").read_text())
    assert np.linalg.norm(np.array(again["far"]["knob"]) - fit["far"]["knob"]) < 0.002


def test_the_calibration_fallback_is_the_cells():
    from team_solution.cabinet import CALIBRATED_T_FLANGE_CAM

    assert np.allclose(CALIBRATED_T_FLANGE_CAM, w.T_FLANGE_CAM)


# ---------------------------------------------------------------- the knob task: T-handle, 2FG7

KNOB_MOVED = (0.02, -0.015)  # m: the knob further out and lower than the task thinks


def test_the_knob_task_knows_the_lock_and_the_2fg7_as_the_cell_has_them():
    """Both read knob.yaml; the rest is in each: the same."""
    from team_solution import knob

    size = w.knob_size()
    assert knob.knob_size() == {k: v for k, v in size.items() if k != "gap"}
    assert (knob.BAR_W, knob.BAR_L, knob.BAR_D) == (size["width"], size["length"],
                                                    size["thickness"])  # fmt: skip
    assert (knob.H_FACE, knob.DISC_D, knob.DISC_T) == (
        size["disc_height"], size["disc_diameter"], w.THANDLE_DISC_T)  # fmt: skip
    assert np.allclose(knob.AXIS_DOOR, w.THANDLE_AXIS)
    assert np.allclose(knob.LOCK_ROT, w.THANDLE_ROT)
    assert np.allclose(knob.TWOFG_BODY, w.TWOFG_BODY)
    assert np.allclose(knob.TWOFG_FINGER, w.TWOFG_FINGER)
    assert (knob.TCP_Z, knob.TWOFG_OPEN) == (w.TWOFG_TCP, w.TWOFG_OPEN)
    model, data = w.build(lock="thandle", gripper="2fg7")
    cell = knob.DoorCell.load()
    n, _, _ = knob.door_plane(cell)
    face = data.geom("knob_disc").xpos + w.THANDLE_DISC_T / 2 * n  # the disc's front
    assert np.linalg.norm(face - knob.nominal_disc(cell)) < 1e-6
    assert np.linalg.norm(data.body("knob").xpos - cell.door_point(knob.AXIS_DOOR)) < 1e-6
    bar = data.geom("knob").xpos  # a T: the bar's middle on the axis
    assert np.linalg.norm(np.cross(bar - data.body("knob").xpos, n)) < 1e-6


def test_the_lock_follows_knob_yaml(tmp_path):
    """Measured values go in knob.yaml; the cell's lock is built from it."""
    f = tmp_path / "knob.yaml"
    f.write_text("width_mm: 20\nlength_mm: 60\nthickness_mm: 10\ndisc_height_mm: 30\n"
                 "disc_diameter_mm: 12\n")  # fmt: skip
    model, data = w.build(lock="thandle", gripper="2fg7", knob_file=f)
    box = 2 * model.geom_size[model.geom("knob").id]  # the bar less its round edges (10 mm)
    assert np.allclose(box + [0.010, 0, 0], [0.020, 0.060, 0.010])
    edge = model.geom_size[model.geom("knob_edge_a").id]
    assert np.allclose(edge[:2], [0.005, 0.030])  # radius: half the thickness; half the length
    assert np.isclose(2 * model.geom_size[model.geom("knob_disc").id][0], 0.012)
    n = data.body("lock").xmat.reshape(3, 3)[:, 2]
    face = data.geom("knob_disc").xpos + w.THANDLE_DISC_T / 2 * n
    assert np.isclose((face - data.body("lock").xpos) @ n, 0.030)
    f.write_text("width_mm: 20\nlength_mm: 60\nthickness_mm: 25\ndisc_height_mm: 20\n"
                 "disc_diameter_mm: 12\n")  # fmt: skip
    with pytest.raises(ValueError, match="no stem"):
        w.build(lock="thandle", gripper="2fg7", knob_file=f)


def _knob_frame(model, data, joints) -> dict:
    """``hw.rgbd()``'s colour frame from ``joints``, without the server."""
    from team_solution.geometry import fk

    data.qpos[w.arm_qpos_index(model)] = joints
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, w.INTRINSICS["height"], w.INTRINSICS["width"]) as r:
        r.update_scene(data, "d455")
        color = r.render().copy()
    return {"color": color, "intrinsics": w.INTRINSICS, "extrinsics": w.hand_eye().tolist(),
            "flange_posture": fk(joints)}  # fmt: skip


@pytest.mark.parametrize("shift", [(0.0, 0.0), KNOB_MOVED], ids=["as-thought", "moved"])
def test_the_camera_finds_the_knobs_white_disc_on_the_doors_plane(shift):
    """One image and the edge's plane (OpenCV): the disc's centre to a fraction of a mm, from 45
    cm slanted 30 deg and 22 cm square, the knob where the task thinks it is or 2.5 cm off; the
    bar upright."""
    from team_solution import knob
    from team_solution.door import _solve

    model, data = w.build(lock="thandle", gripper="2fg7", knob_shift=shift)
    truth = data.geom("knob_disc").xpos.copy()
    cell = knob.DoorCell.load()
    n, _, up = knob.door_plane(cell)
    truth += 0.0005 * n
    guess = knob.nominal_disc(cell)
    for dist, view in ((knob.FAR, knob.far_view(cell)), (knob.NEAR, knob.far_view(cell))):
        q = _solve(knob.look_pose(guess, view, up, dist, w.hand_eye()), knob.GRIP_SEED, "look")
        frame = _knob_frame(model, data, q)
        got = knob.look(frame, cell, guess)
        assert np.linalg.norm(got.disc - truth) < 0.5e-3, (dist, got.disc - truth)
        assert got.along @ up > np.cos(np.radians(2))  # either way round: up
        assert abs(got.distance - dist) < 0.03
        # what RViz shows (knob_task): the circle drawn green round the disc's centre
        img = knob.annotate(frame, cell, guess, got)
        u, v, r = got.px
        ring = img[int(v), int(u + r) - 3 : int(u + r) + 4]
        assert ((ring[:, 1] > 200) & (ring[:, 0] < 100)).any()
        assert img.shape == frame["color"].shape and not np.shares_memory(img, frame["color"])
        guess = got.disc
    none, why = knob.detect(frame, cell, guess + 0.2 * up)  # searched 20 cm off: nothing
    assert none is None and "no bright disc" in why
    assert knob.annotate(frame, cell, guess + 0.2 * up, none, why).shape == frame["color"].shape


def test_the_2fg7_grips_the_bar_only_when_it_is_between_its_fingers():
    """The fingers (mounted inwards) stop on the bar's sides and hold the knob, which then turns
    with them; 12 mm to one side, they close on nothing (33 mm: the server's reading, as on the
    cell, where it adds 33.9 to the real gap)."""
    from mujoco_cell.knob_demo import AS_FOUND
    from team_solution import knob
    from team_solution.door import cabinet_offset

    # the cabinet where it stood on 10.12.: there the gripper goes in straight along the knob's
    # axis (at the CAD's it slides up from below, and 12 mm off, a finger runs into the bar)
    model, data = w.build(lock="thandle", gripper="2fg7", cabinet=w.cabinet_offset(*AS_FOUND))
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    try:
        ref = knob.DoorCell.load()
        c = ref.moved(cabinet_offset(ref, *AS_FOUND))
        n, _, up = knob.door_plane(c)
        off = knob.plan(c, knob.nominal_disc(c) + 0.012 * np.cross(up, n), up)
        assert off.how == "along its axis"
        hw.move_joints(off.pre, speed=1.0)
        hw.move_path(off.approach, speed=0.5)
        g = hw.gripper("close")
        assert g["width_mm"] == 33 and not g["grip_detected"] and not hw.door()["held"]
        # unwatched, the finger on the bar's front shoved the knob in and keyed the lock (REAL:
        # what the task's watched way in, GRASP_FORCE, is for)
        assert hw.door()["keyed"] and hw.door()["knob_in_most_mm"] > w.KNOB_KEYED * 1000
        hw.gripper("open")
        hw.move_path(off.approach[::-1][1:] + [off.pre], speed=0.5)
        with hw.lock:  # a key: the knob back out, the lock as it was
            data.qpos[hw.latch.knob_in] = 0.0
            hw.latch.keyed, hw.latch.deepest, hw.latch.anchor = False, 0.0, 0.0
        p = knob.plan(c, knob.nominal_disc(c), up)
        hw.move_path(p.approach, speed=0.5)  # pre -> the grip, from beside it: 12 mm over
        g = hw.gripper("close", force_n=knob.GRIP_FORCE)
        assert knob.reading_from(hw) == 33.9  # the sim's server: the old one's reading
        assert abs(g["width_mm"] - knob.reading_mm()) < 0.5 and g["grip_detected"]
        assert knob.holding(g)
        assert abs(g["width_mm"] - 55.7) < knob.GRIP_TOL_MM  # what the robot read on 10.12.
        assert hw.door()["held"]
        hw.move_path(p.turn[:9], speed=0.3)  # 9 deg clockwise: open (the robot's 9.4)
        time.sleep(0.3)
        door = hw.door()
        assert abs(door["knob_deg"] + 9) < 1 and not door["locked"]
        hw.gripper("open")
        time.sleep(0.5)
        assert not hw.door()["held"] and hw.door()["knob_deg"] > -8  # its spring turns it back
    finally:
        stop.set()
        loop.join(5)


def test_the_hinge_fit_finds_where_the_hinge_is_from_the_radial_force():
    """The door held on an arc about a hinge 8 mm off: the radial force the door's give makes,
    chunk by chunk, moves the hinge to within a millimetre, and the knob stays near the door's
    arc all the way (near shut only the error across the door shows: it is the one that counts
    there)."""
    from team_solution import knob

    cell = knob.DoorCell.load()
    k = 15e3  # N/m
    fit = knob.HingeFit(cell, knob.nominal_disc(cell))
    fit.stiffness = k
    true = fit.basis @ np.array([0.003, -0.0075])  # m, square to the axis
    a, off, fixed = 0.0, [], []
    while a < 90:
        a += 2.0 if a == 0 else 5.0
        u0, u = fit.radial(a)
        off_arc = (u - u0) @ (fit.offset() - true)  # the planned arc this far outside the door's
        off.append(abs(off_arc))
        fixed.append(abs((u - u0) @ -true))  # about the ICP hinge, not refitted
        fit.add(a, -k * off_arc * u)  # the door pushes the knob back onto its arc
    assert np.linalg.norm(fit.offset() - true) < 0.001
    assert max(fixed) > 0.005 and max(off[2:]) < 0.0015  # 5+ mm off the arc without: 1.5 with
    with pytest.raises(knob.DoorError, match="hinge"):  # 4 cm: not ICP's error, a wrong pose
        far = knob.HingeFit(cell, knob.nominal_disc(cell))
        far.stiffness = k
        for a in (10.0, 20.0, 30.0):
            u0, u = far.radial(a)
            far.add(a, -k * ((u - u0) @ (far.offset() - far.basis @ [0.04, 0.0])) * u)


def test_the_knob_slides_in_past_its_friction_and_too_far_keys_the_lock():
    """REAL 11.12.: the knob slid into the door at ~18 N; pushed in too far, only a key opens the
    door. Under ``KNOB_PUSH`` it holds; over, it slides; past ``KNOB_KEYED`` the lock is keyed:
    turning the knob no longer releases the shut door. Let go, it stays in."""
    model, data = w.build(lock="thandle", gripper="2fg7")
    latch = w.Latch(model)
    knob_body = model.body("knob").id
    mujoco.mj_forward(model, data)
    out = data.body("lock").xmat.reshape(3, 3)[:, 2]  # the knob's axis, out of the edge

    def push(newton: float, seconds: float = 1.0) -> float:
        for _ in range(round(seconds / model.opt.timestep)):
            data.xfrc_applied[knob_body, :3] = -newton * out
            mujoco.mj_step(model, data)
            latch.step(data)
        return latch.pushed_in(data)

    assert push(0.6 * w.KNOB_PUSH) < 0.0005 and not latch.keyed  # held: its friction
    assert push(1.4 * w.KNOB_PUSH) > w.KNOB_KEYED and latch.keyed
    assert push(0.0) > w.KNOB_KEYED  # let go: it stays in
    data.qpos[latch.knob] = w.THANDLE_UNLOCK - 0.01  # turned past where it would open
    _settle(model, data, latch, 0.5)
    assert latch.locked(data) and _settle(model, data, latch, 1.0, torque=50) < 0.5


def test_a_hinge_shift_moves_the_swing_not_the_shut_door():
    """``hinge_shift``: the door swings about another line, the shut door (and the knob on it)
    where it was."""
    ref_m, ref_d = w.build(lock="thandle", gripper="2fg7")
    m, d = w.build(lock="thandle", gripper="2fg7", hinge_shift=(0.02, 0.01))
    for model, data in ((ref_m, ref_d), (m, d)):
        mujoco.mj_forward(model, data)
    assert np.linalg.norm(d.body("knob").xpos - ref_d.body("knob").xpos) < 1e-9
    for model, data in ((ref_m, ref_d), (m, d)):
        data.qpos[model.joint("door").qposadr[0]] = np.radians(30)
        mujoco.mj_forward(model, data)
    assert np.linalg.norm(d.body("knob").xpos - ref_d.body("knob").xpos) > 0.005


def test_the_hinge_fit_counts_the_pull_out():
    """The arc aimed ``out`` past the fitted door's (``HingeFit.pull``): the force the door's
    give makes, chunk by chunk, still finds the hinge, and the knob ends pulled out, not in."""
    from team_solution import knob

    cell = knob.DoorCell.load()
    k = 15e3
    fit = knob.HingeFit(cell, knob.nominal_disc(cell))
    fit.stiffness = k
    true = fit.basis @ np.array([-0.006, 0.009])
    a, f_r = 0.0, []
    while a < 90:
        a += 2.0 if a == 0 else 5.0
        out = fit.pull()
        u0, u = fit.radial(a)
        off_arc = (u - u0) @ (fit.offset() - true) + out  # outside the door's arc
        f_r.append(fit.add(a, -k * off_arc * u, out))
    assert np.linalg.norm(fit.offset() - true) < 0.001
    assert abs(fit.pull() * k - knob.PULL) < 1e-9
    assert max(f_r[3:]) < 0 and abs(f_r[-1] + knob.PULL) < 1.0  # pulled out: PULL


def test_pressing_stops_a_chunk_when_the_knob_is_pushed_in():
    """``knob.Pressing``: the radial force since shut, at the door's angle from the joints;
    two looks over ``PUSH_STOP`` (one is noise) stop, pulling never does."""
    from team_solution import knob

    cell = knob.DoorCell.load()
    q = knob.GRIP_SEED
    t_shut = fk_matrix(q)
    fit = knob.HingeFit(cell, t_shut[:3, 3] + knob.TCP_Z * t_shut[:3, 2])
    u0 = fit.radial(0.0)[0]
    check = knob.Pressing(cell, t_shut, fit, np.r_[2.0 * u0, 0, 0, 0])
    state = {"joints": q}
    assert check(state, np.r_[-30.0 * u0, 0, 0, 0]) is None  # pulled hard: fine
    over = np.r_[(knob.PUSH_STOP + 1 - 2.0) * u0, 0, 0, 0]  # + the base: just over
    assert check(state, over) is None  # once: noise
    stop = check(state, over)
    assert stop is not None and stop[0] > knob.PUSH_STOP and "pressing" in stop[1]


def test_the_knob_task_copes_with_the_localisations_error():
    """The cabinet where it stood on 10.12., the task told it 5 mm and 10 mm off and turned 1
    deg (ICP's error): the open fingers find the knob's depth on the lock's plate (the knob not
    pressed in: the closed touch on it gives the same within 0.4 mm), the probe the door's give,
    and the force moves the hinge to where it is: the door comes open without a force stop."""
    from mujoco_cell.knob_demo import AS_FOUND, run_case
    from mujoco_cell.knob_sweep import hinge_off

    told = [-0.005, 0.010, 1.0]
    out = run_case(AS_FOUND, told, rate=6.0, port=0, open_deg=30.0)
    assert "error" not in out, out.get("error")
    assert out["open_deg"] == 30.0 and out["way_in"] == "along its axis"
    assert abs(out["grip_mm"] - 55.9) < 1.5
    assert out["depth_by"] == "plate"
    assert 2 < out["touch_mm"] < 10  # shallower than the plane: felt
    assert out["truth"]["knob_in_most_mm"] < 0.1  # never pressed in
    assert abs(out["stiffness_n_mm"] - w.DOOR_PLAY_STIFF / 1000) < 3
    want = -np.asarray(hinge_off(told)) / 1000  # the correction: back to the true hinge
    assert np.linalg.norm(np.asarray(out["hinge_mm"]) / 1000 - want) < 0.004
    assert max(out["force_peaks"]) < 40


@pytest.mark.parametrize("eye", [-0.017, 0.007], ids=["real-17mm", "7mm"])
def test_the_grip_finds_the_knob_the_looks_put_off_sideways(eye):
    """The camera's pose reported off sideways (REAL 10.12.: the vision 17 mm off): an open
    finger lands on the bar's front, the way in is tried beside it, the closed fingers touch the
    disc, and the grip, read off-centre (the gap wider than the bar), moves over by half the
    excess, towards the side the force pushes: it holds the knob centred, and the door opens."""
    from mujoco_cell.knob_demo import AS_FOUND, run_case

    out = run_case(AS_FOUND, None, rate=6.0, port=0, open_deg=10.0, eye=eye)
    assert "error" not in out, out.get("error")
    assert out["open_deg"] == 10.0 and out["way_in"] == "along its axis"
    assert abs(out["grip_mm"] - 55.9) < 1.5
    assert abs(out["grip_shift_mm"] + 1000 * eye) < 1.5  # back to where the knob is
    assert abs(out["touch_mm"]) < 2


@pytest.mark.parametrize("plate", ["nearer", "none"])
def test_the_grip_falls_back_to_touching_the_disc(plate, monkeypatch):
    """The lock's plate nearer the disc's face than knob.yaml has it (7 mm: the grip, planned from
    it, closes in front of the bar), or not met at all: the closed fingers touch the disc, and
    the grip holds the bar."""
    from mujoco_cell.knob_demo import AS_FOUND, run_case
    from team_solution import knob

    if plate == "nearer":
        monkeypatch.setattr(knob, "FACE_ABOVE_PLATE", knob.FACE_ABOVE_PLATE + 0.007)
    else:  # the open touch stops short of the plate
        monkeypatch.setattr(knob, "PLATE_OVER", knob.TOUCH_OVER - knob.FACE_ABOVE_PLATE)
    out = run_case(AS_FOUND, None, rate=6.0, port=0, open_deg=5.0)
    assert "error" not in out, out.get("error")
    assert out["depth_by"] == "touch" and out["open_deg"] == 5.0
    assert abs(out["grip_mm"] - 55.9) < 1.5
    assert abs(out["touch_mm"]) < 2


@pytest.mark.parametrize("bug_fixes", [False, True], ids=["as-was", "bug-fixes"])
def test_the_end_stops_load_doesnt_move_the_hinge_with_bug_fixes(bug_fixes, monkeypatch):
    """14.12.: holding the knob at its end stop (no easing off), the robot read ~44 N that went
    once the door moved. Taken as the baseline, it read as the door pushing the knob: the fit
    moved the hinge 31 mm and stopped (here also: the knob pushed in). ``--bug-fixes`` takes the
    baseline again once the door moves, and the door opens without a force stop."""
    from mujoco_cell.knob_demo import AS_FOUND, END_STOP_LOAD, run_case
    from team_solution import knob

    monkeypatch.setattr(knob, "EASE", knob.EASE)  # run_case sets it to 0: put it back after
    out = run_case(AS_FOUND, [-0.005, 0.010, 1.0], rate=6.0, port=0, open_deg=90.0,
                   bug_fixes=bug_fixes, end_stop_load=True)  # fmt: skip
    if not bug_fixes:
        assert "the force puts the hinge" in out.get("error", ""), out
        return
    assert "error" not in out, out.get("error")
    assert out["open_deg"] == 90.0
    assert np.linalg.norm(np.asarray(out["rebased_n"]) + END_STOP_LOAD) < 15  # the load, gone
    assert max(out["force_peaks"]) < knob.FORCE_LIMIT  # no force stop
    assert out["truth"]["knob_in_most_mm"] < 1


def test_the_arc_from_the_gripper_starts_there_and_ends_on_the_plan():
    """``arc``'s ``t_from`` (``--bug-fixes``): the gripper 5 mm and 1 deg off the planned arc:
    the first waypoint near it (no jump), the last on the planned arc."""
    from team_solution import knob

    cell = knob.DoorCell.load()
    q = knob.GRIP_SEED
    t_shut = fk_matrix(q)
    plan, _ = knob.arc(cell, t_shut, 0.0, 10.0, q)
    t_off = fk_matrix(plan[3])  # 0.75 deg on
    t_off[:3, 3] += [0.003, -0.004, 0.0]
    t_off[:3, :3] = rotvec_to_matrix([0.0, 0.0, np.radians(1.0)]) @ t_off[:3, :3]
    path, deg = knob.arc(cell, t_shut, 0.75, 10.0, plan[3], t_from=t_off)
    first, last = fk_matrix(path[0]), fk_matrix(path[-1])
    step = np.linalg.norm(fk_matrix(plan[4])[:3, 3] - fk_matrix(plan[3])[:3, 3])  # one waypoint
    assert np.linalg.norm(first[:3, 3] - t_off[:3, 3]) < step + 0.0005  # no jump
    old = fk_matrix(knob.arc(cell, t_shut, 0.75, 10.0, plan[3])[0][0])
    assert np.linalg.norm(old[:3, 3] - t_off[:3, 3]) > 0.0045  # as was: the 5 mm, at once
    want = knob.door_motion(cell, 10.0) @ t_shut
    assert np.linalg.norm(last[:3, 3] - want[:3, 3]) < 1e-4
    assert deg[-1] == pytest.approx(10.0)


def test_the_knob_plan_keeps_clear_of_the_cell_and_of_itself():
    from mujoco_cell import knob_plan

    for name, best in knob_plan.check():
        assert not knob_plan.short(best), f"{name}: {knob_plan.short(best)}"


@pytest.mark.parametrize(
    "shift, planner", [(KNOB_MOVED, False), ((0.0, 0.0), True)], ids=["knob-moved", "planner"]
)
def test_knob_task_sees_grips_turns_and_pulls_the_door_open_holding_the_knob(shift, planner):
    """Over HTTP, as on the robot: the fingers close once, on the bar, and let go only with
    the door fully open; the knob found where it is, not where the task thought."""
    from team_solution import knob

    model, data = w.build(lock="thandle", gripper="2fg7", knob_shift=shift)
    truth = data.geom("knob_disc").xpos.copy()
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)
    grips = []  # (action, the door's true angle, held)
    try:
        client = HardwareClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=60)
        gripper = client.gripper

        def grip(action, **k):
            grips.append((action, hw.door()["deg"], hw.door()["held"]))
            return gripper(action, **k)

        client.gripper = grip
        plans = _Planner() if planner else None
        out = knob.open_by_knob(client, knob.DoorCell.load(), planner=plans)
    finally:
        server.shutdown()
        stop.set()
        loop.join(5)
    assert [g[0] for g in grips] == ["open", "close", "open"]
    assert grips[2][2] and grips[2][1] > knob.MAX_OPEN - 0.5  # held to the end, let go there
    assert abs(out["grip_mm"] - knob.reading_mm()) < knob.GRIP_TOL_MM  # 55.7, as on the robot
    # the flange's turn: to the end stop (-10) and the grip's give there, eased off 1.5
    assert -12.5 < out["turned_deg"] < -8.0
    assert abs(out["stiffness_n_mm"] - w.DOOR_PLAY_STIFF / 1000) < 3  # the probe: the door's give
    assert np.linalg.norm(out["hinge_mm"]) < 3  # the hinge where the CAD has it: barely moved
    assert out["open_deg"] == knob.MAX_OPEN
    assert np.linalg.norm(np.subtract(out["near"], truth)) < 1e-3
    door = hw.door()
    assert not door["held"]
    if not planner:  # the checked way home leaves it open; the stand-in's straight line home
        assert abs(door["deg"] - knob.MAX_OPEN) < 1  # sweeps through the door (MoveIt doesn't)
    assert np.allclose(hw.joints(), knob.HOME, atol=1e-6)
    if planner:  # the free moves: the two looks, in front of the knob, home (not the first: there)
        assert plans.placed == [None]
        assert [round(d) for _, d in plans.plans] == [0, 0, 0, round(knob.MAX_OPEN)]


def test_replay_cuts_the_recorded_states_into_timed_pieces():
    """``replay.pieces``: a ramp from where the arm is to the first state, repeated times
    dropped, pieces no longer than ``PIECE`` that join end to start."""
    from mujoco_cell import replay

    states = [(10.0 + 0.1 * i, [0.001 * i] * 6, None) for i in range(1000)]  # 100 s
    states.insert(5, (states[4][0], [9.0] * 6, None))  # a repeated time: dropped
    base, cut = replay.pieces(states, [-0.01] * 6)
    assert all(t[-1] - t[0] <= replay.PIECE for t, _ in cut)
    assert all(a[1][-1] == b[1][0] and a[0][-1] == b[0][0] for a, b in zip(cut, cut[1:]))
    assert cut[0][1][0] == [-0.01] * 6 and cut[0][0][0] == 0.0
    assert all(q != [9.0] * 6 for _, qs in cut for q in qs)
    assert abs(base + cut[-1][0][-1] - states[-1][0]) < 0.01  # run time = base + piece time


def test_the_drift_table_takes_the_estimates_own_change_out():
    """``knob.Drift``: the force in free air against the door's angle, both ways averaged; its
    change since shut is taken out of what the hinge fit and the pressing watch read."""
    from team_solution import knob

    samples = [{"deg": d, "way": w_, "force": [0.3 * d + (1 if w_ == "up" else -1), 0, -0.4 * d,
                                              0, 0, 0]}
               for d in (0.0, 10.0, 20.0) for w_ in ("down", "up")]  # fmt: skip
    drift = knob.Drift(samples)
    assert np.allclose(drift.change(15.0), [4.5, 0, -6.0, 0, 0, 0])
    cell = knob.DoorCell.load()
    fit = knob.HingeFit(cell, knob.nominal_disc(cell))
    fit.drift = drift
    assert np.allclose(fit.corrected(20.0, [6.0, 1.0, -8.0]), [0.0, 1.0, 0.0])


def test_the_drift_sweep_reaches_the_arc_and_clears_the_cell():
    """``knob.drift_arc`` from where the arm let go at 90 deg, the cabinet as on 10.12.: back to
    shut, ``DRIFT_BACK`` out, clear of the open door and the cell (``knob_plan``)."""
    from mujoco_cell import knob_plan as kp
    from mujoco_cell.knob_demo import AS_FOUND
    from team_solution import knob
    from team_solution.door import cabinet_offset

    ref = knob.DoorCell.load()
    cell = ref.moved(cabinet_offset(ref, *AS_FOUND))
    _, _, up = knob.door_plane(cell)
    p = knob.plan(cell, knob.nominal_disc(cell), up)
    q, a = knob.drift_arc(cell, fk_matrix(p.turn[-1]), 90.0, p.leave[-1])
    assert a[0] == 0.0 and a[-1] == 90.0
    c = kp.clearance(w.cabinet_offset(*AS_FOUND))
    best = kp.follow(c, q, [90.0] * len(q), [0.0] * len(q), False)
    assert not kp.short(best), best


def test_the_workflow_finds_the_knob_from_the_aruco_marker():
    """``knob_workflow --find-only`` over HTTP at 11.12.'s cabinet, the marker 12 cm under the
    knob: pose3 sees it at a slant, the square looks find the knob where it is, the cabinet's
    turn from the marker's normal near the truth; every motion shown first."""
    from team_solution import knob
    from team_solution import knob_workflow as kw
    from team_solution.door import cabinet_offset, cabinet_shift

    cab = (0.0571, 0.0336, -1.594)
    model, data = w.build(lock="thandle", gripper="2fg7", cabinet=w.cabinet_offset(*cab),
                          aruco={})  # fmt: skip
    truth = data.geom("knob_disc").xpos.copy()
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)

    class Seen(kw.Show):
        paths, markers, looks = 0, [], 0

        def path(self, joints):
            Seen.paths += 1

        def marker(self, frame, mk, where):
            Seen.markers.append((where, mk))

        def look(self, frame, cell, guess, got, why, label):
            Seen.looks += got is not None

    try:
        client = HardwareClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=60)
        cell = knob.DoorCell.load()
        out = kw.run(client, cell, aruco=kw.ARUCO, find_only=True, show=Seen())
    finally:
        server.shutdown()
        stop.set()
        loop.join(5)
    assert Seen.markers[0][0] == "pose3" and Seen.markers[0][1] is not None
    assert np.linalg.norm(np.subtract(out["knob"], truth) + 0.0005 * np.array(out["face_n"])) < 2e-3
    real = cabinet_shift(cell, cabinet_offset(cell, *cab))
    assert abs(out["cabinet"]["turn_deg"] - real["turn_deg"]) < 0.6
    assert Seen.looks >= 2 and Seen.paths >= 6
    assert np.allclose(hw.joints(), knob.HOME, atol=1e-6)


def test_the_latch_on_the_table_catches_the_door():
    """The door pushed open past the latch (its lower edge slides over the block's angled face,
    pushing it down), then let go: the block is up behind it, the magnet holds the door on the
    block's back at ~100 deg, the bracket turned flat to it."""
    model, data = w.build(door_deg=70.0, lock="thandle", gripper="2fg7", base_latch=True,
                          cabinet=w.cabinet_offset(*w.BASE_LATCH_CABINET))  # fmt: skip
    latch, lock = w.BaseLatch(model), w.Latch(model)
    data.eq_active[model.equality("door_lock").id] = 0
    q, dof = model.joint("door").qposadr[0], model.joint("door").dofadr[0]
    dt = model.opt.timestep
    for k in range(int(12.0 / dt)):
        t = k * dt
        if t < 8.0:  # 70 -> 103 deg, then let go
            goal = np.radians(70.0 + 33.0 * t / 8.0)
            data.qfrc_applied[dof] = 400 * (goal - data.qpos[q]) - 40 * data.qvel[dof]
        else:
            data.qfrc_applied[dof] = 0.0
        mujoco.mj_step(model, data)
        lock.step(data)
        latch.step(data)
    s = latch.state(data)
    assert s["pushed_most_mm"] > 20 and s["pushed_mm"] < 1  # pushed down, up again
    assert s["caught"] and s["magnet"] and abs(s["gap_mm"]) < 2
    assert abs(np.degrees(data.qpos[q]) - w.BASE_LATCH_DOOR_DEG) < 0.5
    assert abs(s["yaw_deg"]) < 1


def test_the_latch_workflow_knows_where_the_sims_latch_is():
    """``latch_workflow.LATCH_AT`` (its guess) is the sim's latch (``base_latch_frame``)."""
    from team_solution import latch_workflow as lw

    t = w.base_latch_frame()
    at, n = w.BASE_LATCH_FACE
    assert np.allclose(lw.LATCH_AT["marker"], t[:3, :3] @ at + t[:3, 3], atol=1e-3)
    assert np.allclose(lw.LATCH_AT["normal"], t[:3, :3] @ n, atol=1e-3)
    assert np.allclose(lw.LATCH_AT["inward"], t[:3, 2], atol=1e-3)
    assert abs(lw.LATCH_BACK - (at[2] - w.BASE_LATCH_BACK)) < 1e-4


def test_the_latch_workflow_squares_the_tcp_to_the_doors_inner_face():
    """``latch_workflow --latch-only`` over HTTP, the door caught on the latch: the marker seen,
    the door's inner face from it (its normal within 1 deg, the plane within 3 mm of the truth),
    the TCP 10 cm off it, its z into it."""
    from team_solution import knob
    from team_solution import latch_workflow as lw

    cab = w.cabinet_offset(*w.BASE_LATCH_CABINET)
    model, data = w.build(door_deg=w.BASE_LATCH_DOOR_DEG, lock="thandle", gripper="2fg7",
                          base_latch=True, cabinet=cab)  # fmt: skip
    hw = MujocoHardware(model, data)
    hw.rate = 6.0
    stop = threading.Event()
    loop = threading.Thread(target=hw.loop, kwargs={"until": stop}, daemon=True)
    loop.start()
    hw.running.wait(5)
    server = serve(hw, port=0)
    try:
        client = HardwareClient(f"http://127.0.0.1:{server.server_address[1]}", timeout=60)
        out = lw.run(client, knob.DoorCell.load(), latch_only=True)
        with hw.lock:
            door = data.body("door")
            inward, at = -door.xmat.reshape(3, 3)[:, 2].copy(), door.xpos.copy()
    finally:
        server.shutdown()
        stop.set()
        loop.join(5)
    face = out["inner_face"]
    assert np.degrees(np.arccos(np.clip(np.dot(face["normal"], inward), -1, 1))) < 1.0
    assert abs((np.asarray(face["point"]) - at) @ inward) < 3e-3
    t = fk_matrix(out["joints"])
    assert np.allclose(t[:3, 2], -np.asarray(face["normal"]), atol=1e-3)
    tcp = t[:3, 3] + knob.TCP_Z * t[:3, 2]
    assert abs((tcp - np.asarray(face["point"])) @ face["normal"] - lw.ALIGN_GAP) < 1e-3
