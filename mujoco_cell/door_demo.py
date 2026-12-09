"""
Watch the arm open the door in the MuJoCo cell: starts the cell's hardware server and runs
``team_solution.door`` against it over HTTP, as it would run against the robot.

    python -m mujoco_cell.door_demo                  (make mujoco-door)
    python -m mujoco_cell.door_demo --headless --rate 3
    python -m mujoco_cell.door_demo --latch-deg 90   the door latches at 90 deg (or press Enter)
    python -m mujoco_cell.door_demo --cabinet 0.05 -0.05 -3 2 -4
                                    the cabinet moved, turned and leaning: the task is told where
                                    (as perception would find it on the robot), and the plan is
                                    pinned to the CAD's (world.cabinet_offset's arguments)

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
from mujoco_cell.server import PORT, MujocoHardware, serve
from team_solution.door import MAX_OPEN, DoorCell, DoorError, Terminal, open_door, sim_latched
from team_solution.hw_client import HardwareClient, HardwareError


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--latch-deg", type=float, default=MAX_OPEN,
                    help="the door latches at this true angle (or press Enter)")  # fmt: skip
    ap.add_argument("--cabinet", nargs="+", type=float, metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="the cabinet away from the CAD: m, m, deg [, deg, deg]")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cabinet = w.cabinet_offset(*args.cabinet) if args.cabinet else None
    model, data = w.build(cabinet=cabinet)
    hw = MujocoHardware(model, data)
    hw.rate = args.rate
    server = serve(hw, args.port)
    done = threading.Event()

    def run() -> None:
        try:
            hw.running.wait()
            term = Terminal() if sys.stdin.isatty() else None
            sim = sim_latched(args.latch_deg)
            open_door(HardwareClient(f"http://localhost:{args.port}"), DoorCell.load(),
                      cabinet=cabinet, latched=lambda c: bool(term and term.latched(c)) or sim(c),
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
