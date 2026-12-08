"""
Watch the arm open the door in the MuJoCo cell: starts the cell's hardware server and runs
``team_solution.door`` against it over HTTP, as it would run against the robot.

    python -m mujoco_cell.door_demo                  (make mujoco-door)
    python -m mujoco_cell.door_demo --headless --rate 3
    python -m mujoco_cell.door_demo --cabinet 0.05 -0.03 3 --depth-noise 0.004
                                     the cabinet 5 cm, -3 cm and 3 deg off the CAD, noisy depth

The same in two terminals, the way it goes on the hardware PC:

    make mujoco                                      the cell, on http://localhost:8081
    make door URL=http://localhost:8081              the task (URL=http://localhost:8080: the robot)
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading

from mujoco_cell import world as w
from mujoco_cell.server import PORT, MujocoHardware, add_cabinet_args, serve
from team_solution.door import MAX_OPEN, DoorCell, DoorError, Terminal, open_door, sim_latched
from team_solution.hw_client import HardwareClient, HardwareError


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--latch-deg", type=float, default=MAX_OPEN,
                    help="the door latches at this true angle (or press Enter)")  # fmt: skip
    add_cabinet_args(ap)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model, data = w.build(cabinet=w.cabinet_offset(*args.cabinet))
    hw = MujocoHardware(model, data, depth_noise=args.depth_noise)
    hw.rate = args.rate
    server = serve(hw, args.port)
    done = threading.Event()

    def run() -> None:
        try:
            hw.running.wait()
            term = Terminal() if sys.stdin.isatty() else None
            sim = sim_latched(args.latch_deg)
            open_door(HardwareClient(f"http://localhost:{args.port}"), DoorCell.load(),
                      latched=lambda c: bool(term and term.latched(c)) or sim(c),
                      before_open=term.drain if term else None)  # fmt: skip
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
                hw.loop(viewer)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
