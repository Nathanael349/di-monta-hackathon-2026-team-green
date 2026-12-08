import numpy as np
import pytest

from team_solution import cell_fit
from team_solution import cell_model as c
from team_solution.geometry import fk_matrix


def test_fit_recovers_a_known_machine_position():
    hinge, yaw, door = np.array([0.35, -1.41, 0.01]), 4.0, 85.0
    found = []
    for state, features in (
        ("closed", ("front_free_top", "front_hinge_top", "handle")),
        ("open", ("stud_tip", "free_top")),
    ):
        a = np.radians(yaw - 90 - (door if state == "open" else 0))
        cfg = dict(c.DEFAULTS, hinge_x=hinge[0], hinge_y=hinge[1], dz=hinge[2])
        cfg.update(tilt_back_deg=-2.0, tilt_side_deg=3.0)  # not the defaults
        for f in features:
            found.append((state, f, c.to_world(cell_fit.FEATURES[f], cfg, a)))
    cfg, errors, spread = cell_fit.fit(found)
    keys = ("hinge_x", "hinge_y", "dz", "machine_yaw", "door_open")
    np.testing.assert_allclose([cfg[k] for k in keys], [*hinge, yaw, door], atol=1e-3)
    np.testing.assert_allclose([cfg["tilt_back_deg"], cfg["tilt_side_deg"]], [-2, 3], atol=1e-3)
    assert max(errors.values()) < 0.5
    # even perfect touches are only as good as a real touch (5 mm): say so
    assert 0.003 < spread["hinge_x"] < 0.05 and 0.1 < spread["tilt_back_deg"] < 3


@pytest.fixture(scope="module")
def cell():
    pytest.importorskip("mujoco")
    if not (c.ARM_XML.exists() and c.SCAN.exists()):
        pytest.skip("needs `make mujoco-model` and the module scan in data/")
    return c.build(dict(c.DEFAULTS))


def test_world_is_the_robot_base_frame(cell):
    model, data = cell
    for q in np.random.default_rng(0).uniform(-3, 3, (20, 6)):
        c.pose(model, data, q)
        tool, expected = data.body("tool0"), fk_matrix(q)
        np.testing.assert_allclose(tool.xpos, expected[:3, 3], atol=0.002)
        np.testing.assert_allclose(tool.xmat.reshape(3, 3), expected[:3, :3], atol=1e-3)


def first_hit(model, data, from_hinge, height):
    """What a ray straight at the door's inner face hits first."""
    import mujoco

    door = data.body("door")
    r = door.xmat.reshape(3, 3)
    start = door.xpos + r @ c.door_point(from_hinge, height, 0.3)
    geom = np.array([-1], dtype=np.int32)
    mujoco.mj_ray(model, data, start, -r[:, 0], None, 1, -1, geom, None)
    return model.geom(geom[0]).name if geom[0] >= 0 else None


def test_nut_is_in_the_open_and_the_ring_has_its_hole(cell):
    model, data = cell
    c.pose(model, data, c.HOME, 90)
    assert first_hit(model, data, c.STUD_FROM_HINGE, c.STUD_H) in ("env_stud", "env_nut")
    # inside the hole, outside the tube: the plate, not the module
    hit = first_hit(model, data, c.TUBE_FROM_HINGE, c.TUBE_H)
    assert hit is None or not hit.startswith("env_module")
    assert first_hit(model, data, c.MODULE_FROM_HINGE, 1.50).startswith("env_module")


def test_fit_and_model_agree_where_the_stud_is(cell):
    lean = dict(c.DEFAULTS, tilt_back_deg=3.0, tilt_side_deg=-2.0)
    model, data = c.build(lean)
    for door in (0, 90):
        c.pose(model, data, c.HOME, door)
        expected = c.to_world(cell_fit.FEATURES["stud_tip"], lean, np.radians(-90 - door))
        np.testing.assert_allclose(data.site("nut").xpos, expected, atol=1e-6)
    assert data.site("nut").xpos[2] < 1.6


@pytest.mark.parametrize("worst_mm, saved", [(40.0, False), (6.0, True)])
def test_a_bad_fit_is_not_saved(monkeypatch, tmp_path, worst_mm, saved):
    out = tmp_path / "cell_fit.json"
    monkeypatch.setattr(c, "FIT", out)
    monkeypatch.setattr(cell_fit, "touched", lambda *a: [])
    result = ({"hinge_x": 0.2}, {"open_handle": worst_mm}, {"hinge_x": 0.01})
    monkeypatch.setattr(cell_fit, "fit", lambda found: result)
    monkeypatch.setattr("sys.argv", ["cell_fit", str(tmp_path / "none.json"), "--tip", "0.2"])
    monkeypatch.setattr(cell_fit, "SimHardware", lambda points: type("P", (), {"points": list})())
    if saved:
        cell_fit.main()
    else:
        with pytest.raises(SystemExit):
            cell_fit.main()
    assert out.exists() is saved
