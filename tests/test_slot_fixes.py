"""The 14.12. slot's fixes, made on the hardware PC, in the repo: the trajectory's end held
(else "failed stalled"), a long single move halved (else over 60 s: HTTP 422), the gripper's
reading from the server's range and the grip judged by the width."""

import numpy as np

from team_solution import knob
from team_solution.joint_trajectory import held_end
from team_solution.sim_hw import HOME, SimHardware


def test_each_timed_piece_holds_its_end():
    goal = list(np.add(HOME, [0.3, -0.2, 0.1, 0.0, 0.2, -0.4]))
    ((times, q),) = knob._timing(HOME, [goal], 0.5)
    assert abs(times[-1] - times[-2] - knob.TRAJ_HOLD) < 1e-9
    assert q[-1] == q[-2] and np.allclose(q[-1], goal)
    assert held_end([0.0, 1.0], [HOME, goal])[0] == [0.0, 1.0, 1.0 + knob.TRAJ_HOLD]


def test_a_long_single_move_goes_in_pieces_the_server_takes():
    """Home at 10 % (REAL 14.12.: HTTP 422): one move of 3 rad at 0.04 rad/s, 75 s: in pieces."""
    goal = list(np.add(HOME, [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    pieces = knob._timing(HOME, [goal], 0.04)
    assert len(pieces) >= 2
    assert all(t[-1] <= knob.TRAJ_MAX + knob.TRAJ_HOLD for t, _ in pieces)
    hw = SimHardware()  # the server's checks: <= 60 s, starts where the robot is
    for times, q in pieces:
        assert hw.run_trajectory(times, q)["status"] == "arrived"
    assert np.allclose(hw.joints(), goal)


class Gripper:
    def __init__(self, top, width=None):
        self.top, self.width = top, width

    def gripper_state(self):
        return {"external_range_mm": [self.top - 37.0, self.top], "width_mm": self.width}


def test_the_reading_comes_from_the_servers_range(monkeypatch):
    monkeypatch.setattr(knob, "READING_MM", knob.READING_MM)
    assert knob.reading_from(Gripper(37.0)) == 0.0  # the robot's since 14.12.: the real gap
    assert abs(knob.reading_mm() - knob.grip_mm()) < 1e-9
    assert knob.holding({"width_mm": 21.8, "grip_detected": False})  # REAL 14.12.
    assert not knob.holding({"width_mm": 0.0, "grip_detected": True})  # closed on nothing
    assert knob.reading_from(Gripper(71.0)) == 33.9  # the old one's (the sim's)
    assert knob.holding({"width_mm": 55.7}) and not knob.holding({"width_mm": 33.0})
    assert not knob.holding({"width_mm": None})
