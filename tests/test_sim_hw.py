"""The simulator refuses what the hardware server refuses — keep it that way."""

import json

import numpy as np
import pytest
from PIL import Image

from team_solution.hw_client import HardwareError
from team_solution.sim_hw import HOME, SimHardware


@pytest.fixture
def hw():
    return SimHardware()


def test_moves_arrive(hw):
    q = [0.2] + HOME[1:]
    assert hw.move_joints(q)["status"] == "arrived" and hw.joints() == q
    posture = hw.tcp_posture()
    posture[2] += 0.05
    assert hw.move_posture(posture, linear=True)["status"] == "arrived"
    assert np.allclose(hw.tcp_posture(), posture, atol=1e-5)
    assert hw.move_path([HOME, q, HOME], blend=0.02)["status"] == "arrived"


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda hw: hw.move_joints([7.0] + HOME[1:]), "joint 1"),
        (lambda hw: hw.move_joints(HOME, speed=5.0), "speed"),
        (lambda hw: hw.move_posture(hw.tcp_posture(), speed=5.0), "joint speed"),
        (lambda hw: hw.move_posture([0.5, 0.2, -0.1, 0, 3.14, 0]), "TCP z"),
        (lambda hw: hw.run_trajectory([0, 1], [[0.5] + HOME[1:], HOME]), "starts"),
        (lambda hw: hw.run_trajectory([0, 0.05], [HOME, [0.2] + HOME[1:]]), "joint speed"),
        (lambda hw: hw.go_to_point("nowhere"), "no point"),
    ],
)
def test_refusals_match_the_server(hw, call, match):
    with pytest.raises(HardwareError, match=match):
        call(hw)
    assert hw.joints() == HOME  # nothing moved


def test_points_and_limits_from_hardware_pc_files(tmp_path):
    (tmp_path / "points.yaml").write_text(
        "points:\n- name: a\n  joints: [0.1, -1.5, 1.5, -1.5, -1.5, 0]\n"
    )
    (tmp_path / "hardware.yaml").write_text("limits:\n  joint_speed_max: 0.2\n")
    hw = SimHardware(config=tmp_path / "hardware.yaml", points=tmp_path / "points.yaml")
    assert [p["name"] for p in hw.points()] == ["a"]
    with pytest.raises(HardwareError, match="speed"):
        hw.move_joints(HOME, speed=0.3)


def test_points_saved_as_json_in_the_gui(tmp_path):
    joints = [1e-06, -1.5, 1.5, -1.5, -1.5, 0.0]  # YAML would read 1e-06 as text
    point = {"name": "red_grasp", "joints": joints, "tcp_posture": [0.0] * 6, "shared": False}
    file = tmp_path / "points_2026-12-08_111500.json"
    file.write_text(json.dumps({"saved": "2026-12-08T11:15:00", "points": [point]}))
    hw = SimHardware(points=file)
    assert hw.points() == [point]
    assert hw.go_to_point("red_grasp")["status"] == "arrived" and hw.joints() == joints


def test_replay_frames_saved_in_the_gui(tmp_path):
    Image.fromarray(np.zeros((4, 6, 3), np.uint8)).save(tmp_path / "x_color.png")
    Image.fromarray(np.full((4, 6), 700, np.uint16)).save(tmp_path / "x_depth.png")
    meta = {"intrinsics": {"fx": 5.0}, "depth_scale": 0.001, "camera_mount": "wrist"}
    (tmp_path / "x_meta.json").write_text(json.dumps(meta))
    frame = SimHardware(replay=tmp_path).rgbd()
    assert frame["depth"].dtype == np.uint16 and frame["depth"][0, 0] == 700
    assert frame["intrinsics"]["fx"] == 5.0


def test_gripper_example_on_one_output():
    hw = SimHardware(config={"gripper": {"type": "digital_output"}})
    assert hw.gripper("close")["status"] == "done"
    assert (hw.state()["digital_outputs"] >> 16) & 1 == 1
    assert hw.gripper_state() == {"type": "digital_output", "closed": True}
    hw.gripper("open")
    assert (hw.state()["digital_outputs"] >> 16) & 1 == 0
    with pytest.raises(HardwareError, match="open"):
        hw.gripper("wiggle")
    with pytest.raises(HardwareError, match="2FG7"):
        hw.gripper("close", force_n=30)


def test_twofg_open_close_move(hw):
    assert hw.gripper_state()["width_mm"] == 71.0
    r = hw.gripper("close")
    assert r["status"] == "done" and r["width_mm"] == 33.0 and not r["grip_detected"]
    assert hw.gripper("move", width_mm=50)["width_mm"] == 50.0
    assert hw.gripper("open")["width_mm"] == 71.0
    assert hw.gripper("close", internal=True)["internal_width_mm"] == 47.0


def test_twofg_holds_a_part(hw):
    hw.part_width_mm = 45.0
    r = hw.gripper("close", force_n=30)
    assert r["grip_detected"] and r["width_mm"] == 45.0 and r["force_n"] == 30
    assert hw.gripper("open")["grip_detected"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "move"},
        {"action": "open", "width_mm": 50},
        {"action": "move", "width_mm": 20},
        {"action": "close", "force_n": 81},
        {"action": "close", "force_n": 10},
        {"action": "close", "speed_pct": 5},
        {"action": "wiggle"},
    ],
)
def test_twofg_refuses_like_the_server(hw, kwargs):
    with pytest.raises(HardwareError) as exc:
        hw.gripper(**kwargs)
    assert exc.value.status == 422
    assert hw.gripper_state()["width_mm"] == 71.0
