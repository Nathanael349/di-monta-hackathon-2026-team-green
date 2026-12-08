"""The whole-cell simulation, up to where it passes. Slow (about 25 s)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from team_solution import cell_model as c  # noqa: E402

if not (c.SCAN.exists() and c.ARM_XML.exists()):
    pytest.skip("needs `make mujoco-model` and the module scan in data/", allow_module_level=True)

import cell_sim  # noqa: E402


@pytest.fixture(scope="module")
def results():
    return cell_sim.run(until="remove", quiet=True)


def test_door_rides_over_the_catch_and_rests_on_it(results):
    door = results["door"]
    assert door["ok"], door
    assert 88 < door["rests_on_catch_deg"] < 92


def test_module_goes_from_four_degrees_to_plumb(results):
    swing = results["swing"]
    assert abs(swing["tilt_fastened_deg"]) == pytest.approx(4.0, abs=0.2)
    assert abs(swing["tilt_free_deg"]) < 0.3


@pytest.mark.xfail(
    reason="the module tips off the fingers at its real depth: unproven", strict=True
)
def test_removal_by_the_two_fingers(results):
    remove = results["remove"]
    assert remove["ok"], remove
    assert min(remove["pins_up_mm"]) > cell_sim.NOTCH * 1000
    assert remove["peak_finger_Nm"] < 5.0


def test_nothing_else_is_touched(results):
    assert results["unwanted_contacts_N"] == {}
    assert results["server_would_refuse"] == []
