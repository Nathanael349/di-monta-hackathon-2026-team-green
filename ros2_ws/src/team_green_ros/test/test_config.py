"""The MoveIt config must agree with the hardware interface (names, caps, named poses)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from team_solution.joint_trajectory import JOINT_NAMES
from team_solution.sim_hw import DEFAULT_CONFIG, DEFAULT_POINTS

CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_controller_joints_are_ours():
    ctrl = yaml.safe_load((CONFIG / "moveit_controllers.yaml").read_text())
    joints = ctrl["moveit_simple_controller_manager"]["joint_trajectory_controller"]["joints"]
    assert joints == JOINT_NAMES


def test_limits_within_server_caps():
    limits = yaml.safe_load((CONFIG / "joint_limits.yaml").read_text())
    cap = DEFAULT_CONFIG["limits"]["joint_speed_max"]
    assert set(limits["joint_limits"]) == set(JOINT_NAMES)
    for lim in limits["joint_limits"].values():
        assert lim["max_velocity"] <= cap
        assert lim["max_acceleration"] <= 1.4  # docs/motion.md: ours to respect
    assert limits["default_velocity_scaling_factor"] <= 0.1  # 10 % first


def test_named_poses_match_sim_points():
    srdf = ET.parse(CONFIG / "ur20.srdf").getroot()
    points = {p["name"]: p["joints"] for p in DEFAULT_POINTS}
    states = srdf.findall("group_state")
    assert states
    for state in states:
        values = {j.get("name"): float(j.get("value")) for j in state.findall("joint")}
        expected = points[state.get("name")]
        assert [round(values[n], 3) for n in JOINT_NAMES] == [round(v, 3) for v in expected]
