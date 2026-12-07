import pytest

from team_solution.joint_trajectory import JOINT_NAMES, reorder, sample, to_hw_trajectory
from team_solution.sim_hw import HOME, SimHardware


def test_reorder_maps_by_name():
    names = list(reversed(JOINT_NAMES))
    assert reorder(names, [[6, 5, 4, 3, 2, 1]]) == [[1, 2, 3, 4, 5, 6]]
    with pytest.raises(ValueError, match="lacks"):
        reorder(JOINT_NAMES[:5], [[0] * 5])


def test_to_hw_trajectory_scales_and_drops_repeated_times():
    times, q = to_hw_trajectory([1.0, 1.0, 2.0, 3.0], [[0] * 6, [0] * 6, [1] * 6, [2] * 6], 10)
    assert times == [0.0, 10.0, 20.0] and q == [[0] * 6, [1] * 6, [2] * 6]
    with pytest.raises(ValueError):
        to_hw_trajectory([0, 1], [[0] * 6, [1] * 6], 0.5)
    with pytest.raises(ValueError):
        to_hw_trajectory([0, 0], [[0] * 6, [1] * 6])


def test_sample_interpolates_and_holds():
    assert sample([0, 2], [[0] * 6, [2] * 6], 1) == [1.0] * 6
    assert sample([0, 2], [[0] * 6, [2] * 6], 5) == [2.0] * 6


def test_converted_trajectory_is_accepted_by_sim():
    hw = SimHardware()
    goal = [0.3] + HOME[1:]
    times, q = to_hw_trajectory([0.0, 0.5, 1.0], [HOME, [0.15] + HOME[1:], goal], 2)
    assert hw.run_trajectory(times, q)["status"] == "arrived"
    assert hw.joints() == goal
