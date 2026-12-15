"""
Watch the whole latch workflow in the MuJoCo cell: the knob cell (the T-handle lock, the 2FG7,
the ArUco marker by the knob) with the latch on the robot's table (``world.BASE_LATCH_*``).
Starts the cell's hardware server and runs ``team_solution.latch_workflow`` against it over
HTTP, as it would run against the robot: the knob found, gripped, turned; the door pulled open
past the latch, back onto it (its magnet holds it); the latch's marker seen, the door's inner
face from it, the TCP square to that face.

    python -m mujoco_cell.latch_demo                      (make latch-sim)
    python -m mujoco_cell.latch_demo --aruco              the knob's face from the marker, not ICP
    python -m mujoco_cell.latch_demo --headless --rate 4
    python -m mujoco_cell.latch_demo --serve              the cell only, the workflow run from
                                                          elsewhere (make latch-sim-rviz: RViz's
                                                          node runs it over HTTP)
    python -m mujoco_cell.latch_demo --cabinet DX DY YAW  the cabinet elsewhere (m, m, deg from
                                                          the CAD; default 11.12.'s, which the
                                                          latch is fitted to), the task not told
                                                          (ICP or the marker finds it); the latch
                                                          stays on the table
    python -m mujoco_cell.latch_demo --no-team-parts      without the team cell model's parts
                                                          (the sensor module etc. on the door's
                                                          inner side, the quick changer)
    python -m mujoco_cell.latch_demo --arm-tools fork nut_runner
                                                          the team's other tools on the flange
                                                          (looks only, no contacts). Off by
                                                          default: the fork's ring hides the
                                                          knob from the D455, and neither is
                                                          on the arm for the door

Any other option goes to ``team_solution.latch_workflow`` (``--confirm``, ``--scale``, ...).
"""

from __future__ import annotations

import argparse
import logging
import threading

from mujoco_cell import team_parts as tp
from mujoco_cell import world as w
from mujoco_cell.server import MujocoHardware, knob_cell, serve
from team_solution import latch_workflow

PORT = 8082  # not the cell's 8081: `make mujoco-knob-cell` may be running


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--rate", type=float, default=1.0, help="speed-up: 2 = twice real time")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--serve", action="store_true",
                    help="the cell only, no workflow: till the window closes")  # fmt: skip
    ap.add_argument("--cabinet", nargs=3, type=float, metavar=("DX", "DY", "YAW"),
                    default=list(w.BASE_LATCH_CABINET),
                    help="the cabinet from the CAD (m, m, deg), the task not told")  # fmt: skip
    ap.add_argument("--no-team-parts", action="store_true",
                    help="no sensor module etc. on the door, no quick changer")  # fmt: skip
    ap.add_argument("--arm-tools", nargs="*", default=[], choices=tp.ARM_TOOLS, metavar="TOOL",
                    help=f"on the flange, looks only: {' '.join(tp.ARM_TOOLS)} (they hide the knob "
                    "from the camera)")  # fmt: skip
    args, rest = ap.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model, data = w.build(**knob_cell([]), aruco={}, base_latch=True,
                          cabinet=w.cabinet_offset(*args.cabinet),
                          team_parts=not args.no_team_parts, arm_tools=args.arm_tools)  # fmt: skip
    hw = MujocoHardware(model, data)
    hw.rate = args.rate
    server = serve(hw, args.port)
    port = server.server_address[1]
    done, result = threading.Event(), {}

    def run() -> None:
        if args.serve:
            logging.info("the latch cell on http://localhost:%d: run the workflow against it", port)
            return
        try:
            hw.running.wait()
            result["code"] = latch_workflow.main(["--url", f"http://localhost:{port}", *rest])
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    try:
        if args.headless:
            hw.loop(until=done)
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(model, data) as v:
                v.cam.lookat[:] = [0.0, -0.9, -0.1]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.6, 150, -25
                hw.loop(v)  # the window stays till it's closed: the arm where it stopped
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    logging.info("the door (sim): %s", hw.door())
    return result.get("code", 1)


if __name__ == "__main__":
    raise SystemExit(main())
