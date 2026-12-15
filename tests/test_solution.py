from pathlib import Path

import numpy as np
import pytest

from team_solution import geometry, perception, planning, task
from team_solution.sim_hw import HOME, SimHardware


def small_frame() -> dict:
    """A 64 x 48 frame: table at 0.8 m, an object at 0.5 m; calibrated wrist camera."""
    depth = np.full((48, 64), 800, np.uint16)
    depth[14:34, 22:42] = 500
    return {
        "color": np.zeros((48, 64, 3), np.uint8),
        "depth": depth,
        "depth_scale": 0.001,
        "intrinsics": {"fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0},
        "flange_posture": [0.5, 0.0, 0.6, 0.0, 3.14159, 0.0],
        "camera_mount": "wrist",
        "extrinsics": np.eye(4).tolist(),
    }


def test_posture_matrix_roundtrip():
    posture = [0.1, -0.2, 0.3, 0.4, -1.2, 2.0]
    assert np.allclose(geometry.matrix_to_posture(geometry.posture_to_matrix(posture)), posture)


@pytest.mark.parametrize("deg", [0, 1e-4, 30, 89.9, 90, 135, 179, 179.96, 179.9999, 180])
def test_rotation_vectors_round_trip_up_to_half_a_turn(deg):
    """Near 180 deg the rotation's skew part is noise over sin ~ 0: a square look at the knob is
    179.96 deg about the base, and came back 72 deg (the arm sent to look past the knob)."""
    rng = np.random.default_rng(int(deg * 1000))
    for _ in range(20):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        r = geometry.rotvec_to_matrix(axis * np.radians(deg))
        back = geometry.rotvec_to_matrix(geometry.matrix_to_rotvec(r))
        assert np.abs(back - r).max() < 1e-7


def test_fk_ik_roundtrip():
    q = [0.3, -1.2, 1.4, -1.8, -1.5, 0.4]
    sol = geometry.ik(geometry.fk(q), [v + 0.1 for v in q])
    assert sol is not None and np.allclose(geometry.fk(sol), geometry.fk(q), atol=1e-5)


@pytest.mark.parametrize("tool", [None, [0.0, 0.0, 0.154, 0.0, 0.0, 0.0]])
def test_ik_jacobian_is_fk_differentiated(tool):
    """IK's exact Jacobian (``_chain``) is FK's, by finite differences, near the wrist's
    singularity too; and ``_chain``'s transform is ``fk_matrix``'s."""
    t_tool = geometry.posture_to_matrix(tool) if tool else None
    for q in ([0.3, -1.2, 1.4, -0.5, 0.7, 0.1], [0.86, -0.47, 0.81, 2.8, 1e-3, 0.17]):
        t, jac = geometry._chain(q, t_tool)
        assert np.allclose(t, geometry.fk_matrix(q, tool), atol=1e-12)
        h, fd = 1e-7, np.empty((6, 6))
        for i in range(6):
            dq = np.add(q, np.eye(6)[i] * h)
            t2 = geometry.fk_matrix(dq, tool)
            fd[:3, i] = (t2[:3, 3] - t[:3, 3]) / h
            fd[3:, i] = geometry.matrix_to_rotvec(t2[:3, :3] @ t[:3, :3].T) / h
        assert np.abs(jac - fd).max() < 1e-5


def test_backproject_image_centre_is_on_the_optical_axis():
    k = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
    assert np.allclose(geometry.backproject(320, 240, 0.8, k), [0, 0, 0.8])


def test_depth_at_ignores_missing_pixels():
    depth = np.zeros((20, 20), np.uint16)
    assert geometry.depth_at(depth, 0.001, 10, 10) is None
    depth[8:13, 8:13] = 700
    assert geometry.depth_at(depth, 0.001, 10, 10) == pytest.approx(0.7)


def test_detect_and_locate():
    frame = small_frame()
    dets = perception.locate(perception.detect(frame), frame)
    assert len(dets) == 1 and 22 <= dets[0].u < 42 and 14 <= dets[0].v < 34
    assert dets[0].point_cam[2] == pytest.approx(0.5)
    assert dets[0].point_base is not None


def test_trajectory_respects_limits_and_ends_at_goal():
    goal = [q + 0.5 for q in HOME]
    times, positions = planning.joint_line_trajectory(HOME, goal, v_max=0.5, a_max=1.0)
    assert positions[0] == pytest.approx(HOME) and positions[-1] == pytest.approx(goal)
    assert planning.max_joint_speed(times, positions) <= 0.5 + 1e-6
    assert all(t1 > t0 for t0, t1 in zip(times, times[1:], strict=False))


def test_task_runs_end_to_end_in_sim():
    hw = SimHardware()
    detections = task.run(hw)
    assert detections
    kinds = [k for k, _ in hw.log if k != "joints"]
    assert kinds == ["point", "point", "trajectory"]
    assert hw.joints() == pytest.approx(HOME)


def test_relative_posture_base_and_tool():
    p = [0.5, 0.1, 0.4, np.pi, 0.0, 0.0]  # tool z points down (-z of base)
    up = geometry.relative_posture(p, [0, 0, 0.05], frame="base")
    assert np.allclose(up[:3], [0.5, 0.1, 0.45])
    approach = geometry.relative_posture(p, [0, 0, 0.05], frame="tool")
    assert np.allclose(approach[:3], [0.5, 0.1, 0.35])  # along the tool's z = down
    turned = geometry.relative_posture(p, [0, 0, 0, 0, 0, 0.3], frame="tool")
    assert np.allclose(turned[:3], p[:3])


def test_cartesian_trajectory_runs_in_sim():
    hw = SimHardware()
    start = hw.tcp_posture()
    times = list(np.linspace(0.0, 2.0, 41))
    postures = [
        geometry.relative_posture(start, [0, 0, 0.1 * t / 2.0], frame="base") for t in times
    ]
    t, q = planning.postures_to_joint_trajectory(
        times, postures, hw.joints(), hw.info()["tcp_offset"]
    )
    assert hw.run_trajectory(t, q)["status"] == "arrived"
    assert np.allclose(hw.tcp_posture()[:3], postures[-1][:3], atol=1e-4)


def test_depth_nearer_than_the_camera_can_measure_is_dropped():
    """The gripper in the D455's view: depth under MIN_DEPTH is noise, not the scene."""
    from team_solution.cabinet import MIN_DEPTH, depth_cloud

    depth = np.full((40, 60), 1000, np.uint16)  # 1 m
    depth[:10] = 150  # 0.15 m: the gripper at the top of the image
    frame = {
        "depth": depth,
        "depth_scale": 0.001,
        "intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 30.0, "cy": 20.0},
        "camera_mount": "static",
        "extrinsics": np.eye(4).tolist(),
    }
    z = depth_cloud(frame, stride=1)[:, 2]
    assert len(z) > 0 and z.min() > MIN_DEPTH


def test_the_3d_view_draws_the_arm_where_the_kinematics_has_it():
    """team_solution.viz: the arm's lines end at the flange of fk_matrix; off, it does nothing."""
    from team_solution.door import HOME
    from team_solution.geometry import fk_matrix
    from team_solution.viz import Viz, arm_points

    for q in [HOME, *np.random.default_rng(0).uniform(-3, 3, (5, 6))]:
        segments, flange = arm_points(q)
        assert np.allclose(flange, fk_matrix(q), atol=1e-9)
        assert np.allclose(segments[-1][-1], flange[:3, 3])
    off = Viz(None)
    assert not off.on
    off.setup(None)  # all no-ops, whatever they are given
    off.cabinet(None)
    off.robot(HOME)
    off.camera({}, None)
    off.stages([object()])
    off.scalar("x", 1.0)
    off.text("x")
    off.stop()
    off.hold()


def test_the_3d_view_records_a_run(tmp_path):
    """With rerun installed: the cell, the arm, a camera frame and a plan go to a .rrd file."""
    pytest.importorskip("rerun")
    from team_solution.door import HOME, DoorCell, plan_push
    from team_solution.viz import Viz

    out = tmp_path / "run.rrd"
    viz = Viz(f"save:{out}", "test")
    cell = DoorCell.load()
    viz.setup(cell)
    viz.robot(HOME)
    viz.cabinet(None, 10.0)
    viz.stages(plan_push(cell))
    frame = {
        "color": np.zeros((40, 60, 3), np.uint8),
        "depth": np.full((40, 60), 1000, np.uint16),
        "depth_scale": 0.001,
        "intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 30.0, "cy": 20.0, "width": 60, "height": 40},
        "joints": list(HOME),
    }
    viz.camera(frame, np.eye(4), np.zeros((5, 3)))
    viz.scalar("fit/rms_mm", 1.0)
    viz.rr.disconnect()
    assert out.stat().st_size > 10_000


def test_the_knob_detector_finds_the_white_disc_and_the_bar_to_a_fraction_of_a_pixel():
    pytest.importorskip("cv2", reason="`make install`: opencv-python-headless")
    """OpenCV: a grey plate, the black T-bar turned 20 deg, the white disc in its middle, seen
    at a slant (an ellipse)."""
    from team_solution import knob

    h, w = 400, 500
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    img = np.full((h, w), 45.0)  # the door
    img[60:360, 160:340] = 150  # the plate
    c = np.array([251.3, 270.6])
    t = np.radians(20)
    up = np.array([np.sin(t), -np.cos(t)])  # image: along the bar
    side = np.array([-up[1], up[0]])
    rel = np.stack([xx - c[0], yy - c[1]], -1)
    along, across = rel @ up, rel @ side
    img[(np.abs(along) < 90) & (np.abs(across) < 22)] = 12  # the bar
    img[(along / 19.0) ** 2 + (across / 17.0) ** 2 < 1] = 245  # the disc, slanted
    color = np.repeat(img[..., None], 3, axis=2).astype(np.uint8)
    disc = knob.find_disc(color, c + [9, -7], 18.0, 80)
    assert disc is not None and np.hypot(disc["u"] - c[0], disc["v"] - c[1]) < 0.3
    assert abs(disc["r"] - np.sqrt(19 * 17)) < 1.0
    d = knob.find_bar(color, disc, 170.0)
    assert d is not None and abs(d @ up) > np.cos(np.radians(2))  # a T: either way round
    assert knob.find_disc(color, [60.0, 60.0], 18.0, 40) is None  # nothing white there


def test_the_knob_tasks_moveit_scene_has_the_2fg7_the_lock_and_no_rocker():
    from team_solution import knob
    from team_solution.door import CELL_FILE, DoorCell
    from team_solution.scene import CellScene

    scene = CellScene.load(CELL_FILE)
    bare = knob.without_rocker(scene)
    v, f = bare.door
    assert len(f) < len(scene.door[1]) and (v[f][:, :, 0] <= knob.DOOR_EDGE).all()
    tool = knob.tool_shapes(scene)
    assert set(tool) == {"twofg_body", "finger_a", "finger_b", "d455"}
    tips = tool["finger_a"].pos[2] + tool["finger_a"].size[2] / 2
    assert abs(tips - (knob.TCP_Z + knob.PAD_TIP)) < 1e-9
    cell = DoorCell.load()
    shut, opened = knob.lock_shapes(cell)["lock"], knob.lock_shapes(cell, None, 90.0)["lock"]
    n, _, _ = knob.door_plane(cell)
    assert abs((shut.pos - knob.nominal_disc(cell)) @ n + knob.H_FACE / 2) < 1e-9
    radius = [np.linalg.norm((b.pos - cell.hinge)[:2]) for b in (shut, opened)]
    assert abs(radius[0] - radius[1]) < 1e-9  # round the hinge


@pytest.mark.parametrize("detector, tol", [("opencv", 1e-3), ("net", 2.5e-3)])
@pytest.mark.parametrize("name", ["far", "near"])
def test_the_knob_detector_on_the_real_knob(name, detector, tol, monkeypatch):
    """The real D455 frames of the knob (slot 10.12., cropped): the silver key cylinder on the
    black bar, 45 cm and 30 cm away, 24 and 31 deg slanted. The detector finds the disc where it
    did on the robot (the grip that followed held the bar), and the bar upright. The centre
    detector (``knob_net``, the robot's default) within 2.5 mm of it (1.1, 1.4)."""
    import json

    import cv2

    from team_solution import knob

    here = Path(__file__).parent / "data/knob_real"
    meta = json.loads((here / f"{name}.json").read_text())
    color = cv2.cvtColor(cv2.imread(str(here / f"{name}.png")), cv2.COLOR_BGR2RGB)
    frame = {"color": color, **meta}
    cell = knob.DoorCell.load().moved(np.array(meta["cabinet"]))
    then = np.array(meta["disc_found_then"])
    monkeypatch.setattr(knob, "DETECTOR", detector)
    got, why = knob.detect(frame, cell, knob.nominal_disc(cell))
    assert got is not None, why
    assert np.linalg.norm(got.disc - then) < tol
    _, _, up = knob.door_plane(cell)
    assert got.along @ up > np.cos(np.radians(3))
    assert knob.annotate(frame, cell, then, got).shape == color.shape


def test_the_workflow_places_the_cabinet_by_its_knobs_face():
    """``knob_workflow.placed``: the CAD's knob moved onto the face's normal and the knob found;
    a face square to the CAD's gives the CAD back."""
    from team_solution import knob
    from team_solution import knob_workflow as kw
    from team_solution.door import DoorCell, cabinet_offset

    cell = DoorCell.load()
    real = cell.moved(cabinet_offset(cell, 0.04, -0.03, 2.0))
    n, _, up = knob.door_plane(real)
    t = kw.placed(cell, n, knob.nominal_disc(real), disc=True)
    assert np.allclose(t, cabinet_offset(cell, 0.04, -0.03, 2.0), atol=1e-9)
    n0, _, _ = knob.door_plane(cell)
    assert np.allclose(kw.placed(cell, n0, cell.door_point(knob.AXIS_DOOR)), np.eye(4), atol=1e-9)
    assert np.allclose(kw.upright([0.6, 0.8, 0.0]), [0, 0, 1])


def test_the_centre_detector_says_not_found_where_there_is_no_knob():
    """``knob_net`` on a frame without the knob (grey) and searched away from it: nothing; the
    auto choice is the net on the robot, OpenCV in the sim."""
    import cv2

    from team_solution import knob, knob_net

    assert knob_net.locate(np.full((720, 1280, 3), 90, np.uint8)) is None
    color = cv2.cvtColor(cv2.imread(str(Path(__file__).parent / "data/knob_real/near.png")),
                         cv2.COLOR_BGR2RGB)  # fmt: skip
    hit = knob_net.locate(color)
    assert hit is not None and hit.peak > knob_net.MIN_PEAK
    assert knob_net.locate(color, near=(hit.u + 120, hit.v), radius=40) is None

    class Robot:
        def state(self):
            return {}

    class Sim:
        def state(self):
            return {"door": {"deg": 0.0}}

    try:
        assert knob.choose_detector(Robot()) == "net"
        assert knob.choose_detector(Sim()) == "opencv"
    finally:
        knob.DETECTOR = "opencv"


def test_the_latch_is_felt_in_the_force_as_the_door_passes_it():
    """``LatchFeel`` on a made-up opening: 5 N +- 2 N of noise and a slow drift, then the door on
    the latch (+20 N over 99-102 deg), then free again: met, let go, done one degree on; the
    chunks shortened from 80 deg. Noise alone (a single 15 N spike) is no latch."""
    from team_solution.latch_workflow import LatchFeel

    rng = np.random.default_rng(0)
    feel = LatchFeel()
    assert feel.limit(70.0, 75.0) == 75.0 and feel.limit(78.0, 83.0) == 80.0
    assert feel.limit(85.0, 90.0) == 86.0
    for deg in np.arange(0.0, 106.0, 0.2):
        f = 5.0 + 0.03 * deg + rng.normal(0, 2.0) + (20.0 if 99.0 <= deg < 102.0 else 0.0)
        f += 15.0 if abs(deg - 60.0) < 0.1 else 0.0  # one spike
        feel.sample(float(deg), f)
        if feel.done(float(deg)):
            break
    got = feel.report()
    assert 98.9 <= got["met_deg"] <= 99.5 and 101.9 <= got["passed_deg"] <= 102.5
    assert abs(deg - got["passed_deg"] - 1.0) < 0.3 and got["peak_n"] > 15


def test_no_latch_is_felt_where_there_is_none():
    from team_solution.latch_workflow import LatchFeel

    rng = np.random.default_rng(1)
    feel = LatchFeel()
    for deg in np.arange(0.0, 110.0, 0.2):
        feel.sample(float(deg), 5.0 + 0.05 * deg + rng.normal(0, 2.0))
    assert feel.report()["met_deg"] is None and not feel.done(110.0)
