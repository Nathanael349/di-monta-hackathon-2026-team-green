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


def test_fk_ik_roundtrip():
    q = [0.3, -1.2, 1.4, -1.8, -1.5, 0.4]
    sol = geometry.ik(geometry.fk(q), [v + 0.1 for v in q])
    assert sol is not None and np.allclose(geometry.fk(sol), geometry.fk(q), atol=1e-5)


def test_backproject_image_centre_is_on_the_optical_axis():
    k = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
    assert np.allclose(geometry.backproject(320, 240, 0.8, k), [0, 0, 0.8])


def test_depth_at_ignores_missing_pixels():
    depth = np.zeros((20, 20), np.uint16)
    assert geometry.depth_at(depth, 0.001, 10, 10) is None
    depth[8:13, 8:13] = 700
    assert geometry.depth_at(depth, 0.001, 10, 10) == pytest.approx(0.7)


def test_detect_and_locate(monkeypatch, tmp_path):
    monkeypatch.setattr(perception, "DEFAULT_WEIGHTS", tmp_path / "missing.pt")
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


def test_task_runs_end_to_end_in_sim(monkeypatch, tmp_path):
    monkeypatch.setattr(perception, "DEFAULT_WEIGHTS", tmp_path / "missing.pt")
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


def test_detect_yolo_and_locate_knob_and_m6_bolt():
    class FakeBoxes:
        xyxy = np.array([[20.0, 14.0, 40.0, 34.0], [28.0, 20.0, 36.0, 28.0]])
        conf = np.array([0.82, 0.94])
        cls = np.array([0, 1])

        def __len__(self) -> int:
            return len(self.conf)

    class FakeResult:
        names = {0: "door_knob", 1: "m6_bolt"}
        boxes = FakeBoxes()

    class FakeYolo:
        def predict(self, image, conf=0.25, imgsz=1280, verbose=False):
            assert image.size == (64, 48)
            return [FakeResult()]

    frame = small_frame()
    dets = perception.locate(perception.detect_yolo(frame, model=FakeYolo()), frame)
    assert [d.label for d in dets] == ["m6_bolt", "door_knob"]
    assert dets[0].u == 32 and dets[0].v == 24 and dets[0].bbox == (28, 20, 36, 28)
    assert dets[0].point_cam is not None and dets[0].point_cam[2] == pytest.approx(0.5)
    assert dets[0].point_base is not None
    assert dets[1].u == 30 and dets[1].v == 24 and dets[1].bbox == (20, 14, 40, 34)
