"""The nut and module jobs' geometry (team_solution.module_jobs, door_module): no robot, no sim."""

import numpy as np
import pytest

from team_solution import door as dt
from team_solution import door_module as dm
from team_solution import module_jobs as mj
from team_solution.door import CELL_FILE, DoorCell

CABINET = {"dx_m": 0.0571, "dy_m": 0.0336, "turn_deg": -1.594}


@pytest.fixture(scope="module")
def cell() -> DoorCell:
    return DoorCell.load(CELL_FILE)


@pytest.mark.parametrize("deg", [85.0, 99.75, 110.0])
def test_door_pose_from_the_inner_face(cell, deg):
    """The door's angle from its inner face's normal, the hinge moved onto the face's plane."""
    moved = cell.moved(dt.cabinet_offset(cell, CABINET["dx_m"], CABINET["dy_m"],
                                         CABINET["turn_deg"]))  # fmt: skip
    origin, r = moved.door_frame(deg)
    inward = -r[:, 2]
    p = origin + r @ [0.40, 0.30, 0.0] + 0.003 * inward  # the face seen 3 mm off
    d, info = mj.door_pose(cell, CABINET, p, inward)
    assert info["door_deg"] == pytest.approx(deg, abs=0.01)
    assert info["hinge_to_plane_mm"] == pytest.approx(-3.0, abs=0.1)
    np.testing.assert_allclose(d[:3, :3], r, atol=1e-6)
    np.testing.assert_allclose(d[:3, 3], origin + 0.003 * inward, atol=1e-6)


def test_module_geometry():
    """The hole leans with the module (4 deg), out of the plate; the nut's seat on the stud."""
    a = dm.hole_axis()
    assert a[2] < -0.99  # out of the inner face: -z
    assert np.degrees(np.arccos(-a[2])) == pytest.approx(dm.MODULE_TILT, abs=0.01)
    seat = dm.nut_inner()
    np.testing.assert_allclose(seat[:2], dm.stud()[:2])
    assert seat[2] == pytest.approx(-dm.NUT_SEAT)
    assert dm.top_hinge()[1] > dm.hole_centre()[1]


def test_swing_turns_the_bottom_out():
    """Swung about the top hinge, a point below it goes out of the door's inner face."""
    d = np.eye(4)
    below = np.eye(4)
    below[:3, 3] = dm.hole_centre()
    out = mj.swung(d, below, 22.5)
    assert out[2, 3] < below[2, 3] - 0.1  # into -z: out of the inner face
    hinge = dm.top_hinge()
    assert np.linalg.norm(out[:3, 3] - hinge) == pytest.approx(np.linalg.norm(below[:3, 3] - hinge))


def test_laid_on_the_bench():
    """Laid: the hole's axis up, its centre over BENCH just above the table."""
    t = mj.laid()
    np.testing.assert_allclose(t[:3, :3] @ dm.hole_axis(), [0, 0, 1], atol=1e-9)
    hole = t[:3, :3] @ dm.hole_centre() + t[:3, 3]
    np.testing.assert_allclose(hole, [*dm.BENCH, dm.TABLE_TOP + 0.004], atol=1e-9)


def test_on_axis_points_the_tool_along_it():
    axis = np.array([0.0, -1.0, 0.0])
    t = mj.on_axis(np.zeros(3), axis, np.array([1.0, 0, 0]), 0.3, 0.1, 90.0)
    np.testing.assert_allclose(t[:3, 2], -axis, atol=1e-12)
    np.testing.assert_allclose(t[:3, 3], axis * 0.4, atol=1e-12)
    assert np.linalg.det(t[:3, :3]) == pytest.approx(1.0)
