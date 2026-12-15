"""robot.yaml (team_solution.params): read, checked, set on the code; not on a sim."""

import numpy as np
import pytest

from team_solution import knob, params
from team_solution import knob_workflow as kw

ATTRS = ("GRIP_FORCE", "REGRIP_FORCE", "HELD_MM", "GRIP_TOL_MM", "SLIP_MM", "TURN", "TURN_MIN",
         "EASE", "TURN_TORQUE", "TURN_FORCE", "FACE_ABOVE_PLATE", "FORCE_LIMIT", "OPEN_MM",
         "TWOFG_OPEN", "READING_SET")  # fmt: skip


@pytest.fixture
def restore(monkeypatch):
    """The code's values back after the test (``apply`` sets module globals)."""
    for a in ATTRS:
        monkeypatch.setattr(knob, a, getattr(knob, a))
    monkeypatch.setattr(kw, "ARUCO", dict(kw.ARUCO))
    monkeypatch.setattr(kw, "MARKER_DEPTH", kw.MARKER_DEPTH)


def test_the_shipped_file_is_valid_and_sets_the_robots_marker(restore):
    cli = params.apply()
    assert cli == {"scale": 1.0, "open_deg": 90.0, "bug_fixes": True}
    assert kw.ARUCO == {"dict": "DICT_4X4_50", "id": 7, "side": 0.093}
    assert knob.GRIP_FORCE == 80 and knob.EASE == 0.0 and knob.READING_SET is None
    assert np.isclose(knob.TURN, -np.radians(15)) and knob.TURN < 0  # clockwise


def test_values_reach_the_code(restore, tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text("gripper:\n  open_gap_mm: 40\n  reading_offset_mm: 2.5\n  grip_force_n: 70\n"
                 "knob:\n  turn_max_deg: 20\n  face_above_plate_mm: 26\n"
                 "aruco:\n  id: 3\n  side_mm: 76\n  depth_mm: 1\n")  # fmt: skip
    params.apply(f)
    assert (knob.OPEN_MM, knob.TWOFG_OPEN, knob.GRIP_FORCE) == (40.0, 0.04, 70)
    assert np.isclose(knob.TURN, -np.radians(20)) and np.isclose(knob.FACE_ABOVE_PLATE, 0.026)
    assert (kw.ARUCO["id"], kw.ARUCO["side"], kw.MARKER_DEPTH) == (3, 0.076, 0.001)

    class Hw:  # a fixed offset wins over the server's range
        def gripper_state(self):
            return {"external_range_mm": [33.0, 71.0]}

    assert knob.reading_from(Hw()) == 2.5


@pytest.mark.parametrize("text", ["gripper:\n  grip_froce_n: 80\n", "grippr:\n  slip_mm: 1\n",
                                  "gripper:\n  grip_force_n: 200\n"])  # fmt: skip
def test_a_typo_or_a_wrong_value_stops_before_anything_moves(restore, tmp_path, text):
    f = tmp_path / "r.yaml"
    f.write_text(text)
    with pytest.raises(ValueError):
        params.apply(f)


@pytest.mark.parametrize("backend, read", [("mujoco", False), ("team-sim", False),
                                           ("ur", True), (None, True)])  # fmt: skip
def test_robot_yaml_is_read_unless_the_server_is_a_sim(restore, monkeypatch, backend, read):
    monkeypatch.setattr(params, "_backend", lambda url: backend)
    args = params.parse(kw.parser, ["--url", "http://x:1", "--aruco"])
    assert (kw.ARUCO["id"] == 7) == read and args.bug_fixes == read
    assert args.marker_id == kw.ARUCO["id"]  # the parser's default: the file's
    args = params.parse(kw.parser, ["--url", "http://x:1", "--scale", "0.1", "--no-bug-fixes"])
    assert args.scale == 0.1 and not args.bug_fixes  # the command line wins


def test_params_none_and_a_file_on_a_sim(restore, monkeypatch, tmp_path):
    monkeypatch.setattr(params, "_backend", lambda url: "mujoco")
    params.parse(kw.parser, ["--params", "none"])
    assert kw.ARUCO["id"] == 0
    params.parse(kw.parser, ["--params", str(params.ROBOT_FILE)])  # asked for: read
    assert kw.ARUCO["id"] == 7
