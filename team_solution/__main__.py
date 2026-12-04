"""
Run the team's solution against the hardware server.

    python -m team_solution                     # hardware PC, server on localhost
    python -m team_solution --dry-run           # look and perceive only, no task motion
    python -m team_solution --url http://<hardware-pc>:8080
    python -m team_solution --sim               # own PC: no server, no robot
    python -m team_solution --sim --replay data/cell_recordings --points data/points.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys

from team_solution import task
from team_solution.hw_client import HardwareClient, HardwareError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="team_solution", description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080", help="hardware server")
    parser.add_argument("--dry-run", action="store_true", help="look and perceive only")
    sim = parser.add_argument_group("simulation (own PC, no server)")
    sim.add_argument("--sim", action="store_true", help="use SimHardware instead of the server")
    sim.add_argument("--replay", help="folder of frames recorded on the cell (Save frame)")
    sim.add_argument("--points", help="points (.json or .yaml) from the hardware PC")
    sim.add_argument("--hw-config", help="hardware.yaml from the hardware repo (limits)")
    sim.add_argument("--realtime", action="store_true", help="moves take their real time")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.sim:
        from team_solution.sim_hw import SimHardware

        hw = SimHardware(args.hw_config, args.points, args.replay, args.realtime)
    else:
        hw = HardwareClient(args.url)
    try:
        detections = task.run(hw, dry_run=args.dry_run)
    except (task.TaskError, HardwareError) as err:
        logging.error("stopped: %s", err)
        return 1
    except KeyboardInterrupt:
        hw.stop()
        logging.warning("interrupted: robot stopped")
        return 130
    logging.info("done: %d detection(s)", len(detections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
