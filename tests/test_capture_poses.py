"""capture_poses: the route, and a full run against the simulator."""

import json

import numpy as np
import pytest
from PIL import Image

from team_solution import capture_poses as cp
from team_solution.door import DoorError
from team_solution.sim_hw import SimHardware


def test_route_goes_through_pose2_to_the_knob_view():
    assert cp.route(["pose1", "pose2"]) == [("pose1", True), ("pose2", True)]
    assert cp.route(["pose1", "knob_view"]) == [
        ("pose1", True), ("pose2", False), ("knob_view", True)]  # fmt: skip
    assert cp.route(["knob_view", "pose1"])[1] == ("pose2", False)


def test_load_poses_reads_the_session_file(tmp_path):
    f = tmp_path / "poses.json"
    f.write_text(json.dumps({"note": "rad", "pose1": cp.POSES["pose1"], "safe_route": "..."}))
    assert cp.load_poses(f) == {"pose1": cp.POSES["pose1"]}
    f.write_text(json.dumps({"pose1": [0, 1]}))
    with pytest.raises(ValueError, match="6"):
        cp.load_poses(f)


def test_captures_at_pose1_and_pose2(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(cp, "STILL_S", 0.0)
    hw = SimHardware()
    done = cp.run(hw, cp.POSES, ["pose1", "pose2"], 2, 0.6, tmp_path)
    assert list(done) == ["pose1", "pose2"]
    assert np.allclose(hw.joints(), cp.POSES["pose2"])
    for name in done:
        assert len(list((tmp_path / name).glob("*_color.png"))) == 2
        meta = json.loads((tmp_path / name / f"{name}_0_meta.json").read_text())
        assert np.allclose(meta["joints"], cp.POSES[name]) and meta["extrinsics"] is not None
        depth = np.asarray(Image.open(tmp_path / name / f"{name}_0_depth.png"))
        assert depth.dtype == np.uint16
    assert set(json.loads((tmp_path / "poses.json").read_text())) == {"pose1", "pose2"}


def test_stops_when_told(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    hw = SimHardware()
    before = hw.joints()
    with pytest.raises(DoorError, match="stopped"):
        cp.run(hw, cp.POSES, ["pose1"], 1, 0.6, tmp_path)
    assert hw.joints() == before
