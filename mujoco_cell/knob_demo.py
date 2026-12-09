"""
Watch the arm open the door by its knob in the MuJoCo cell: the T-handle lock and the OnRobot
2FG7. Starts the cell's hardware server and runs ``team_solution.knob`` against it over HTTP, as it
would run against the robot: the camera finds the knob's white disc, the fingers grip the paddle,
turn it, and pull the door open holding it.

    python -m mujoco_cell.knob_demo                       (make mujoco-knob)
    python -m mujoco_cell.knob_demo --headless --rate 4
    python -m mujoco_cell.knob_demo --knob 0.02 -0.015    the knob 2 cm further out and 1.5 cm
                                                          lower than the task thinks: the camera
                                                          finds it

With MoveIt planning the free moves, in three terminals:

    make mujoco-knob-cell                                 the cell, on http://localhost:8081
    make ros-mujoco                                       MoveIt + RViz
    make knob-moveit URL=http://localhost:8081            the task
"""

from __future__ import annotations

import argparse
import logging
import threading

from mujoco_cell import world as w
from mujoco_cell.server import PORT, MujocoHardware, knob_cell, serve
from team_solution.door import DoorCell, DoorError
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.knob import MAX_OPEN, open_by_knob


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--knob", nargs=2, type=float, default=[0.0, 0.0], metavar=("DX", "DY"),
                    help="the knob moved from where the task thinks it is (m)")  # fmt: skip
    ap.add_argument("--open-deg", type=float, default=MAX_OPEN, help="pull the door this far")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model, data = w.build(**knob_cell(args.knob))
    hw = MujocoHardware(model, data)
    hw.rate = args.rate
    server = serve(hw, args.port)
    done = threading.Event()

    def run() -> None:
        try:
            hw.running.wait()
            out = open_by_knob(HardwareClient(f"http://localhost:{args.port}", timeout=120),
                               DoorCell.load(), end_deg=args.open_deg)  # fmt: skip
            logging.info("done: %s", out)
        except (DoorError, HardwareError) as err:
            logging.error("stopped: %s", err)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    try:
        if args.headless:
            hw.loop(until=done)
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.lookat[:] = [-0.3, -0.9, 0.4]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 40, -20
                hw.loop(viewer)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
