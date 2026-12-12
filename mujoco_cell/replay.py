"""
Replay a recorded knob run in the MuJoCo cell: the arm driven through the joints the robot
reported (``calls.jsonl``'s ``state`` samples, as timed trajectories), the knob held as it was,
and the force the sim reads set beside the robot's. What the door did to the knob shows in the
sim's truth: how far the knob was pushed into the door (the T-handle's play) and whether that
keyed the lock.

    python -m mujoco_cell.replay CAPTURE_DIR turn15b open3 open5 --cabinet 0.0571 0.0336 -1.59
    ... --hinge 0.015 0.0                the door's hinge off the CAD's (m, door frame)
    ... --grip-joints J1 .. J6 (deg)     where the arm held the shut door (default: the first
                                         run's first state)

The runs are played one after another (the arm moved from where one ended to where the next
starts). Prints per run: at each ``chunk_done`` (the door task's chunks) the radial force (on the
tool, + outwards = the tool pressing the knob in) the robot read and the sim reads, both from
the door's shut force; and the knob's push-in at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from mujoco_cell import world as w
from mujoco_cell.server import MujocoHardware, knob_cell
from team_solution.door import DoorCell, cabinet_offset
from team_solution.geometry import fk_matrix
from team_solution.knob import TCP_Z, HingeFit, door_deg

PIECE = 40.0  # s: a replayed trajectory is cut into pieces this long (the server's most: 60)
SAMPLE = 0.05  # s (sim time) between the sim's force samples


def load(run_dir: Path) -> tuple[list, list, dict]:
    """A run's ``(t, joints, tcp_force)`` states, its gripper calls ``(t, kwargs)``, and its
    events by name (lists)."""
    states, grips, events = [], [], {}
    for line in (run_dir / "calls.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "event" in r:
            events.setdefault(r["event"], []).append(r)
        elif r.get("call") == "state" and isinstance(r.get("result"), dict):
            s = r["result"]
            states.append((r["t"], s["joints"], s.get("tcp_force")))
        elif r.get("call") == "gripper":
            grips.append((r["t"], r.get("args"), r.get("kwargs") or {}))
    return states, grips, events


def pieces(states, start_q) -> tuple[float, list[tuple[list, list]]]:
    """The states as timed trajectories from ``start_q``: a ramp there first if needed (2 s),
    repeated times dropped, cut every ``PIECE`` s. Returns the run's time at the trajectories'
    0 and the pieces."""
    times, q = [0.0], [list(start_q)]
    gap = float(np.abs(np.subtract(states[0][1], start_q)).max())
    t_off = 2.0 + gap / 0.05 if gap > 1e-4 else 0.0
    for t, j, _ in states:
        tt = t - states[0][0] + t_off + 1e-3
        if tt > times[-1] + 1e-3:
            times.append(tt)
            q.append(list(j))
    out, i = [], 0
    while i < len(times) - 1:
        k = i
        while k + 1 < len(times) and times[k + 1] - times[i] <= PIECE:
            k += 1
        k = max(k, i + 1)
        out.append((times[i : k + 1], q[i : k + 1]))
        i = k
    return states[0][0] - t_off - 1e-3, out


def replay(cap: Path, runs, cabinet, hinge=(0.0, 0.0), grip_joints=None, rate: float = 4.0,
           grip_force: float = 60.0) -> dict:  # fmt: skip
    """Play ``runs`` (folders in ``cap``) in the cell; returns per run the samples
    ``(run time, joints, sim force, sim truth)`` and the truth at the end."""
    dx, dy, yaw = cabinet[:3]
    t_cab = w.cabinet_offset(dx, dy, yaw)
    if len(cabinet) > 3:
        t_cab[2, 3] += cabinet[3]
    model, data = w.build(cabinet=t_cab, hinge_shift=hinge, **knob_cell([0.0, 0.0]))
    hw = MujocoHardware(model, data)
    hw.rate = rate
    loaded = {r: load(cap / r) for r in runs}
    first = loaded[runs[0]][0][0][1]
    q0 = list(np.radians(grip_joints)) if grip_joints is not None else list(first)
    hw.q = [float(v) for v in q0]
    data.qpos[hw.arm] = hw.q
    out, done = {}, threading.Event()

    def worker() -> None:
        try:
            hw.running.wait()
            time.sleep(0.5)
            hw.gripper("close", force_n=grip_force)
            held = hw.door()["held"]
            logging.info("gripped: %s, %.1f mm", held, hw.gripper_state().get("width_mm", 0))
            for run in runs:
                states = loaded[run][0]
                base, cut = pieces(states, hw.q)
                samples = []
                for times, q in cut:
                    d0 = data.time
                    go = threading.Thread(target=hw.run_trajectory, args=(times, q))
                    go.start()  # it returns once there: sampled meanwhile
                    while go.is_alive():
                        s = hw.state()
                        samples.append((base + times[0] + data.time - d0, list(s["joints"]),
                                        list(s["tcp_force"]), s["door"]))  # fmt: skip
                        time.sleep(SAMPLE / rate)
                out[run] = samples
                logging.info("%s replayed: %s", run, hw.door())
        except Exception as err:  # noqa: BLE001 — reported, the loop stopped
            logging.exception("replay: %s", err)
            out["error"] = str(err)
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    hw.loop(until=done)
    out["truth"] = hw.door()
    return out


def report(cap: Path, runs, got: dict, cabinet) -> list[dict]:
    """At each ``chunk_done`` of the runs: the door's angle, the radial force (N, on the tool,
    + outwards: the tool pressing the knob in) the robot read and the sim read, each from its
    force when the door was shut (``open_start``; the sim: its force there), and how far the
    sim's knob was in (mm). Logged and returned."""
    cell = DoorCell.load()
    cell = cell.moved(cabinet_offset(cell, *cabinet[:3]))
    loaded = {r: load(cap / r) for r in runs}
    fit = t_shut = None
    rows, f_real0, f_sim0 = [], None, None
    for run in runs:
        samples = got.get(run) or []
        if not samples:
            continue
        _, _, events = loaded[run]
        ts = np.array([s[0] for s in samples])
        at = lambda t: samples[int(np.argmin(np.abs(ts - t)))]  # noqa: E731
        for e in events.get("open_start", []):
            if t_shut is None:  # the knob turned, held, the door shut: the task's t_shut
                states = loaded[run][0]
                i = int(np.argmin([abs(st[0] - e["t"]) for st in states]))
                t_shut = fk_matrix(states[i][1])
                fit = HingeFit(cell, t_shut[:3, 3] + TCP_Z * t_shut[:3, 2])
            f_real0 = np.asarray(e["f_shut"][:3], float) if f_real0 is None else f_real0
            f_sim0 = np.asarray(at(e["t"])[2][:3], float) if f_sim0 is None else f_sim0
        for e in events.get("chunk_done", []):
            if f_real0 is None:
                continue
            t, joints, f, truth = at(e["t"])
            deg = door_deg(cell, t_shut, fk_matrix(e["joints"]))
            u = fit.radial(deg)[1]
            row = {"run": run, "deg": round(deg, 1),
                   "real_n": round(float((np.asarray(e["force"][:3]) - f_real0) @ u), 1),
                   "sim_n": round(float((np.asarray(f[:3]) - f_sim0) @ u), 1),
                   "sim_door_deg": truth["deg"], "knob_in_mm": truth.get("knob_in_mm")}  # fmt: skip
            rows.append(row)
            logging.info("%s", row)
    logging.info("the sim at the end: %s", got.get("truth"))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("capture", type=Path)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cabinet", nargs="+", type=float, default=[0.0, 0.0, 0.0],
                    metavar="DX DY YAW [UP]")  # fmt: skip
    ap.add_argument("--hinge", nargs=2, type=float, default=[0.0, 0.0], metavar=("DX", "DZ"))
    ap.add_argument("--grip-joints", nargs=6, type=float, metavar="DEG")
    ap.add_argument("--rate", type=float, default=4.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    got = replay(args.capture, args.runs, args.cabinet, args.hinge, args.grip_joints, args.rate)
    report(args.capture, args.runs, got, args.cabinet)


if __name__ == "__main__":
    main()
