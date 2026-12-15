"""
``robot.yaml``: the values to change at the robot without touching code (the gripper, the knob's
turn, the force limits, the ArUco marker, the run's defaults). ``apply`` sets them on
``team_solution.knob`` and ``team_solution.knob_workflow`` and returns the command line's
defaults from it; ``parse`` does both for a workflow's ``main``: ``--params FILE`` (default
``robot.yaml``; ``none``: the code's own values), then the parser built with them. The
command line still wins.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

ROBOT_FILE = Path(__file__).with_name("robot.yaml")
log = logging.getLogger(__name__)


def _knob(attr, f=float):
    def put(v):
        from team_solution import knob

        setattr(knob, attr, f(v))

    return put


def _open_gap(v):
    from team_solution import knob

    knob.OPEN_MM, knob.TWOFG_OPEN = float(v), float(v) / 1000


def _reading(v):
    from team_solution import knob

    knob.READING_SET = None if str(v).strip().lower() == "auto" else float(v)


def _aruco(key, f):
    def put(v):
        from team_solution import knob_workflow as kw

        kw.ARUCO[key] = f(v)  # in place: find_marker's default is this dict

    return put


def _depth(v):
    from team_solution import knob_workflow as kw

    kw.MARKER_DEPTH = float(v) / 1000


def _below(v):
    from team_solution import knob_workflow as kw

    kw.KNOB_BELOW = float(v) / 1000


def _force(v):
    if not 20 <= float(v) <= 140:
        raise ValueError(f"a grip force of {v} N: the 2FG7 takes 20-140 (the server: <= 80)")
    return int(round(float(v)))


# section -> key -> what to set; "cli" keys are the command line's defaults
SETTERS = {
    "run": {"speed_scale": "cli:scale", "open_deg": "cli:open_deg", "bug_fixes": "cli:bug_fixes"},
    "gripper": {
        "open_gap_mm": _open_gap,
        "reading_offset_mm": _reading,
        "grip_force_n": _knob("GRIP_FORCE", _force),
        "regrip_force_n": _knob("REGRIP_FORCE", _force),
        "held_min_mm": _knob("HELD_MM"),
        "grip_tolerance_mm": _knob("GRIP_TOL_MM"),
        "slip_mm": _knob("SLIP_MM"),
    },
    "knob": {
        "turn_max_deg": _knob("TURN", lambda v: -np.radians(abs(float(v)))),  # clockwise: -
        "turn_min_deg": _knob("TURN_MIN", lambda v: np.radians(abs(float(v)))),
        "ease_deg": _knob("EASE", lambda v: np.radians(float(v))),
        "end_stop_torque_nm": _knob("TURN_TORQUE"),
        "turn_force_limit_n": _knob("TURN_FORCE"),
        "face_above_plate_mm": _knob("FACE_ABOVE_PLATE", lambda v: float(v) / 1000),
        "touch": _knob("TOUCH", bool),
        "depth_offset_mm": _knob("DEPTH_OFFSET", lambda v: float(v) / 1000),
    },
    "door": {"force_limit_n": _knob("FORCE_LIMIT")},
    "aruco": {
        "dict": _aruco("dict", str),
        "id": _aruco("id", int),
        "side_mm": _aruco("side", lambda v: float(v) / 1000),
        "depth_mm": _depth,
        "knob_below_mm": _below,
    },
}
CLI_TYPES = {"scale": float, "open_deg": float, "bug_fixes": bool}


def load(path=ROBOT_FILE) -> dict:
    """The file's values, checked: every section and key known (a typo is an error)."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text()) or {}
    for section, values in raw.items():
        if section not in SETTERS or not isinstance(values, dict):
            raise ValueError(f"{path}: unknown section {section!r} ({', '.join(SETTERS)})")
        for key in values:
            if key not in SETTERS[section]:
                raise ValueError(f"{path}: unknown {section}.{key} "
                                 f"({', '.join(SETTERS[section])})")  # fmt: skip
    return raw


def apply(path=ROBOT_FILE) -> dict:
    """``path``'s values set on ``knob`` / ``knob_workflow`` (each logged); returns the command
    line's defaults (``scale``, ``open_deg``, ``bug_fixes``)."""
    raw, cli, used = load(path), {}, []
    for section, values in raw.items():
        for key, v in values.items():
            if v is None:
                continue
            put = SETTERS[section][key]
            if isinstance(put, str):
                name = put.split(":", 1)[1]
                cli[name] = CLI_TYPES[name](v)
            else:
                put(v)
            used.append(f"{section}.{key}={v}")
    log.info("params (%s): %s", path, ", ".join(used))
    return cli


SIM_BACKENDS = ("mujoco", "team-sim")  # /api/info's "backend" of our sims


def _backend(url: str) -> str | None:
    """The server's ``backend`` (``/api/info``), or ``None`` if it doesn't answer."""
    from team_solution.hw_client import HardwareClient, HardwareError

    try:
        return HardwareClient(url, timeout=5).info().get("backend")
    except (HardwareError, OSError, ValueError):
        return None


def parse(parser, argv=None, keep=("scale", "open_deg", "bug_fixes")) -> argparse.Namespace:
    """``--params`` first, applied: a file, ``none`` (not read), or not given: ``robot.yaml``,
    unless the server at ``--url`` is one of our sims (``SIM_BACKENDS``: they keep the code's
    values, the sim's marker is another); then ``parser()`` (its defaults read the values just
    set) with the file's command-line defaults among ``keep``; the command line parsed."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--params")
    pre.add_argument("--url", default="http://localhost:8080")
    pre.add_argument("--marker-pdf")
    first, _ = pre.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = first.params
    if path is None:
        backend = None if first.marker_pdf else _backend(first.url)
        if backend in SIM_BACKENDS:
            log.info("params: %s is a sim (%s): %s not read (--params FILE to read one)",
                     first.url, backend, ROBOT_FILE.name)  # fmt: skip
            path = "none"
        else:
            path = str(ROBOT_FILE)
    cli = {}
    if path.lower() != "none":
        cli = apply(path)
    ap = parser()
    ap.set_defaults(**{k: v for k, v in cli.items() if k in keep})
    return ap.parse_args(argv)
