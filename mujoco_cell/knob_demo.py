"""
Watch the arm open the door by its knob in the MuJoCo cell: the T-handle lock and the OnRobot
2FG7. Starts the cell's hardware server and runs ``team_solution.knob`` against it over HTTP, as it
would run against the robot: the camera finds the knob's key cylinder, the fingers grip the bar,
turn it clockwise to its end stop, and pull the door open holding it.

    python -m mujoco_cell.knob_demo                       (make mujoco-knob)
    python -m mujoco_cell.knob_demo --headless --rate 4
    python -m mujoco_cell.knob_demo --knob 0.02 -0.015    the knob 2 cm further out and 1.5 cm
                                                          lower than the task thinks: the camera
                                                          finds it
    python -m mujoco_cell.knob_demo --as-found            the cabinet where it stood on 10.12.
                                                          (data/session_20261210), the task told
    python -m mujoco_cell.knob_demo --cabinet DX DY YAW   the cabinet moved (m, m, deg), the task
                                                          told (as the localisation would)
    python -m mujoco_cell.knob_demo --as-found --told 0 0.01 0
                                                          the task told the cabinet 1 cm off where
                                                          it is (the localisation's error)
    ... --hinge 0.015 0                                   the door's hinge 1.5 cm off the CAD's
    ... --no-adapt                                        the hinge not corrected from the force
    ... --end-stop-load                                   14.12.'s 44 N, read while the knob is
                                                          held at its end stop, gone once the
                                                          door moves (the hinge error, hold2)
    ... --bug-fixes                                       knob.py's --bug-fixes: with
                                                          --end-stop-load, the door opens

Many errors at once, in parallel: ``python -m mujoco_cell.knob_sweep`` (make knob-sweep).

With MoveIt planning the free moves, in three terminals:

    make mujoco-knob-cell                                 the cell, on http://localhost:8081
    make ros-mujoco                                       MoveIt + RViz
    make knob-moveit URL=http://localhost:8081            the task
"""

from __future__ import annotations

import argparse
import logging
import threading

import numpy as np

from mujoco_cell import world as w
from mujoco_cell.server import PORT, MujocoHardware, knob_cell, serve
from team_solution import knob as knob_task
from team_solution.door import DoorCell, DoorError, cabinet_offset
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.knob import BUG_FIXES_HELP, MAX_OPEN, open_by_knob

# the cabinet as found on the cell, 10.12. (data/session_20261210/cell_as_found.json)
AS_FOUND = [0.0868, 0.0083, 1.91]
END_STOP_LOAD = np.array([-6.7, 43.8, 12.9])  # N: REAL 14.12., the knob held at its end stop


def add_end_stop_load(hw: MujocoHardware) -> None:
    """14.12.: holding the knob at its end stop (no easing off), the robot read ~44 N more,
    gone once the door moved. Adds it to ``hw``'s force while the knob is turned and the door
    shut. The caller sets ``knob.EASE`` to 0 (held at the end stop, as on the robot: the
    default since 15.12.)."""
    plain = hw.tcp_force

    def tcp_force():
        f, door = plain(), hw.door()
        if door and door["deg"] < 0.5 and door["knob_deg"] < -7.0:  # turned, the door shut
            f[:3] = (np.asarray(f[:3]) + END_STOP_LOAD).tolist()
        return f

    hw.tcp_force = tcp_force


def run_case(
    cabinet=None,
    told=None,
    knob=(0.0, 0.0),
    rate: float = 1.0,
    port: int = PORT,
    open_deg: float = MAX_OPEN,
    adapt: bool = True,
    viewer: bool = False,
    eye: float = 0.0,
    hinge=(0.0, 0.0),
    measure: bool = False,
    drift=None,
    bug_fixes: bool = False,
    end_stop_load: bool = False,
) -> dict:
    """
    One run of the task in the cell: the cabinet at ``cabinet`` (DX DY YAW from the CAD, or
    ``None``), the task told ``cabinet + told`` (the localisation's error; ``None``: none).
    ``eye``: the camera's pose reported this far off along its x (m, sideways at the looks: the
    hand-eye calibration's error), so the looks see the knob that far off sideways. ``hinge``:
    the door's hinge off the CAD's (m, door frame: ``world.build``'s ``hinge_shift``), unknown
    to the task (ICP sees the door, not its hinge). ``measure``, ``drift``, ``bug_fixes``:
    ``open_by_knob``'s. ``end_stop_load``: ``add_end_stop_load``, and the knob held at its end
    stop (``knob.EASE`` 0, for the process).
    Returns the task's ``out``, or ``{"error": why}``.
    """
    real = list(cabinet) if cabinet is not None else None
    if told is not None:
        base = real if real is not None else [0.0, 0.0, 0.0]
        belief = [b + e for b, e in zip(base, told)]
    else:
        belief = real
    model, data = w.build(**knob_cell(knob), cabinet=w.cabinet_offset(*real) if real else None,
                          hinge_shift=hinge)  # fmt: skip
    hw = MujocoHardware(model, data)
    hw.rate = rate
    hw.eye_error[0, 3] = eye
    if end_stop_load:
        add_end_stop_load(hw)
        knob_task.EASE = 0.0
    server = serve(hw, port)
    port = server.server_address[1]  # port 0: any free one
    done, result = threading.Event(), {}

    def run() -> None:
        try:
            hw.running.wait()
            cell = DoorCell.load()
            cab = cabinet_offset(cell, *belief) if belief else None
            hw_client = HardwareClient(f"http://localhost:{port}", timeout=120)
            result.update(open_by_knob(hw_client, cell, cabinet=cab, end_deg=open_deg, adapt=adapt,
                                       measure=measure, drift=drift,
                                       bug_fixes=bug_fixes))  # fmt: skip
            logging.info("done: %s", result)
        except (DoorError, HardwareError) as err:
            logging.error("stopped: %s", err)
            result["error"] = str(err)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    try:
        if not viewer:
            hw.loop(until=done)
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(model, data) as v:
                v.cam.lookat[:] = [-0.3, -0.9, 0.4]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.2, 40, -20
                hw.loop(v)
    finally:
        server.shutdown()
        server.server_close()
    result.setdefault("truth", hw.door())
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--knob", nargs=2, type=float, default=[0.0, 0.0], metavar=("DX", "DY"),
                    help="the knob moved from where the task thinks it is (m)")  # fmt: skip
    ap.add_argument("--open-deg", type=float, default=MAX_OPEN, help="pull the door this far")
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW",
                    help="the cabinet moved from the CAD (m, m, deg), the task told")  # fmt: skip
    ap.add_argument("--as-found", action="store_true",
                    help=f"the cabinet as it stood on 10.12.: --cabinet {AS_FOUND}")  # fmt: skip
    ap.add_argument(
        "--told",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "YAW"),
        help="the task told the cabinet this far off (m, m, deg): ICP's error",
    )
    ap.add_argument("--eye", type=float, default=0.0, metavar="DX",
                    help="the camera reported this far off sideways (m)")  # fmt: skip
    ap.add_argument("--hinge", nargs=2, type=float, default=[0.0, 0.0], metavar=("DX", "DZ"),
                    help="the door's hinge off the CAD's (m: towards the knob, out of the "
                         "door's front), the task not told")  # fmt: skip
    ap.add_argument("--no-adapt", action="store_true", help="don't correct the hinge from force")
    ap.add_argument(
        "--end-stop-load",
        action="store_true",
        help="14.12.'s 44 N at the knob's end stop, gone once the door moves",
    )
    ap.add_argument("--bug-fixes", action="store_true", help=BUG_FIXES_HELP)
    args = ap.parse_args(argv)
    if args.as_found:
        args.cabinet = AS_FOUND
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_case(args.cabinet, args.told, args.knob, args.rate, args.port, args.open_deg,
             not args.no_adapt, viewer=not args.headless, eye=args.eye,
             hinge=args.hinge, bug_fixes=args.bug_fixes,
             end_stop_load=args.end_stop_load)  # fmt: skip


if __name__ == "__main__":
    main()
