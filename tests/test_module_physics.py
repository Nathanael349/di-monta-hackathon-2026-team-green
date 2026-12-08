"""The removal physics keeps its two anchors: the observed swing, and a removal that works."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from team_solution import cell_model as c  # noqa: E402

if not c.SCAN.exists():
    pytest.skip("data/docs/model.stl is not here", allow_module_level=True)

import module_physics as m  # noqa: E402


def test_nut_off_it_swings_to_plumb_with_the_pendulum_period():
    _, s = m.swing(m.P())
    assert s["fastened"] == pytest.approx(0.0, abs=0.2)
    assert s["rest"] == pytest.approx(4.0, abs=0.5)  # observed: 4 deg, then plumb
    assert s["period"] == pytest.approx(1.23, abs=0.05)


def test_jaws_from_below_remove_it_within_the_finger_limit():
    r = m.removal(m.P())
    assert r["ok"], r["trace"]
    assert r["finger_Nm"] < 5.0  # each finger platform, the datasheet's limit
    assert r["jaw_N"] < 80.0  # the squeeze stays under the grip force cap
    assert r["tube_N"] == 0.0


def test_too_short_a_push_leaves_it_hooked():
    assert not m.removal(replace(m.P(), lift=0.008))["unhooked"]
