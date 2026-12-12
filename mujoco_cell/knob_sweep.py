"""
How the knob task copes with the localisation's error: the cabinet where it stood on 10.12.,
the task told it a little off (as ICP with some error would), one run per error, in parallel,
headless. The camera in the sim has no error of its own (no ICP is run here): what is tested
is the task's use of a wrong cabinet pose, the plane, the knob's axis, the hinge.

    python -m mujoco_cell.knob_sweep                  (make knob-sweep) the grid below, the hinge
                                                      corrected from the force and not
    python -m mujoco_cell.knob_sweep --told 0 0.01 0 --told 0.005 0 1   these errors only
    python -m mujoco_cell.knob_sweep --adapt on       only with the correction
    python -m mujoco_cell.knob_sweep --eye            the looks off sideways instead: EYES
    python -m mujoco_cell.knob_sweep --eye 12 -17     these (mm along the camera's x)
    python -m mujoco_cell.knob_sweep --hinge          the door's hinge off the CAD's instead:
                                                      HINGES (ICP can't see it)
    python -m mujoco_cell.knob_sweep --hinge 15 0 --hinge 0 -15   these (mm, door frame)

Errors: DX DY (m, base frame) and YAW (deg, about the door's foot), added to where the cabinet
is (``cabinet_offset``'s parameters). ``--eye``: the cabinet where it is, the camera reported off
sideways (the hand-eye's error, ``run_case``'s ``eye``): the looks put the knob that far off
across the bar, the grip has to find it (``knob.grasp``). Per run: did the door open, the
largest force change per chunk (mean and max over the chunks), how far the hinge was off and how
far the task moved it, the grip's width read and how far sideways it moved to centre, the most
radial force pressing the knob into the door (``knob.Pressing``), how far it went in and whether
that keyed the lock (the sim's truth: ``world.KNOB_KEYED``).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # eight runs at once: one core each (set first)

import numpy as np  # noqa: E402

AS_FOUND = [0.0868, 0.0083, 1.91]
# mm, mm, deg: one at a time, then together
GRID = [(0, 0, 0), (5, 0, 0), (-5, 0, 0), (10, 0, 0), (-10, 0, 0), (0, 5, 0), (0, -5, 0),
        (0, 10, 0), (0, -10, 0), (0, 0, 1), (0, 0, -1), (0, 0, 2), (0, 0, -2), (5, 5, 1),
        (-5, 5, -1), (10, 10, 2), (-10, -10, -2)]  # fmt: skip
EYES = [0, 3, -3, 7, -7, 12, -12, 17, -17, 22, -22]  # mm sideways
# mm, the door's frame (towards the knob, out of its front): the hinge off the CAD's
HINGES = [(0, 0), (15, 0), (-15, 0), (0, 15), (0, -15), (15, 15), (-15, 15), (-15, -15),
          (30, 0), (0, 30)]  # fmt: skip


def hinge_off(told) -> np.ndarray:
    """mm: where the task thinks the hinge is (at the knob's height) minus where it is, square
    to the hinge's axis."""
    from team_solution import knob
    from team_solution.door import DoorCell, cabinet_offset

    ref = DoorCell.load()
    true = ref.moved(cabinet_offset(ref, *AS_FOUND))
    belief = ref.moved(cabinet_offset(ref, *np.add(AS_FOUND, told)))
    ax = knob._hinge(true)
    k = knob.nominal_disc(true)

    def foot(c):  # the hinge's axis nearest the knob
        h = c.door_frame(0.0)[0]
        return h + ((k - h) @ ax) * ax

    d = foot(belief) - foot(true)
    return 1000 * (d - (d @ ax) * ax)


def one(job) -> dict:
    told, adapt, port, rate, eye, open_deg, hinge = job
    os.environ.setdefault("MUJOCO_GL", "egl")
    import logging

    logging.basicConfig(level=logging.WARNING)
    from mujoco_cell.knob_demo import run_case

    err = [told[0] / 1000, told[1] / 1000, told[2]]
    try:
        out = run_case(AS_FOUND, err, rate=rate, port=port, adapt=adapt, eye=eye / 1000,
                       open_deg=open_deg, hinge=[h / 1000 for h in hinge])  # fmt: skip
    except Exception as e:  # a crash in one run: report it, go on with the others
        out = {"error": f"{type(e).__name__}: {e}"}
    return {"told": told, "adapt": adapt, "eye": eye, "open": open_deg, "out": out,
            "hinge": hinge, "hinge_off": hinge_off(err).tolist()}  # fmt: skip


def row(r: dict) -> str:
    o = r["out"]
    peaks = o.get("force_peaks") or [np.nan]
    dx, dy, yaw = r["told"]
    hx, hz = r["hinge"]
    told = f"{dx:+3g} {dy:+3g} {yaw:+2g} {r['eye']:+3g} {hx:+3g} {hz:+3g}"
    opened = o.get("open_deg", o.get("truth", {}).get("deg", np.nan))
    ok = "ok " if "error" not in o and opened >= r["open"] - 1 else "NO "
    moved = o.get("hinge_mm")
    truth = o.get("truth", {})
    pressed = max(o.get("pressed_n") or [np.nan])
    key = "KEYED" if truth.get("keyed") else ""
    return (
        f"{told:>21}  {'on ' if r['adapt'] else 'off'}  {ok} {opened:5.1f}  "
        f"{np.mean(peaks):5.1f} {np.max(peaks):5.1f}  "
        f"{np.linalg.norm(r['hinge_off']):5.1f}  "
        f"{f'{np.linalg.norm(moved):5.1f}' if moved is not None else '    -'}  "
        f"{o.get('grip_mm', '-')!s:>5}  {o.get('grip_shift_mm', '-')!s:>5}  "
        f"{o.get('turned_deg', '-')!s:>5}  {pressed:5.1f} {truth.get('knob_in_most_mm', '-')!s:>5} "
        f"{key:5}  {(o.get('error') or '')[:70]}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--told", nargs=3, type=float, action="append",
                    metavar=("DX_MM", "DY_MM", "YAW"),
                    help="an error to run (mm, mm, deg); repeat; default: the grid")  # fmt: skip
    ap.add_argument("--eye", nargs="*", type=float, metavar="MM",
                    help="the looks off sideways (mm); no values: EYES")  # fmt: skip
    ap.add_argument("--hinge", nargs="*", type=float, action="append", metavar="MM",
                    help="the hinge off the CAD's (DX DZ mm, door frame); repeat; alone: "
                         "HINGES")  # fmt: skip
    ap.add_argument("--open-deg", type=float, default=90.0, help="pull the door this far")
    ap.add_argument("--adapt", choices=("on", "off", "both"), default="both")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--rate", type=float, default=4.0, help="sim speed-up per run")
    ap.add_argument("--port", type=int, default=8090, help="the first run's port, then +1...")
    args = ap.parse_args(argv)
    errors = [tuple(t) for t in args.told] if args.told else GRID
    modes = {"on": [True], "off": [False], "both": [False, True]}[args.adapt]
    jobs = [(t, a, 0.0, (0, 0)) for t in errors for a in modes]
    told = [tuple(t) for t in args.told] if args.told else [(0, 0, 0)]
    if args.eye is not None:  # sideways: the cabinet told right, the correction on
        jobs = [(t, True, e, (0, 0)) for t in told for e in (args.eye or EYES)]
    if args.hinge is not None:  # the hinge off: the cabinet told right
        hinges = [tuple(h) for h in args.hinge if len(h) == 2] or HINGES
        jobs = [(t, a, 0.0, h) for t in told for h in hinges for a in modes]
    jobs = [(t, a, args.port + i, args.rate, e, args.open_deg, h)
            for i, (t, a, e, h) in enumerate(jobs)]  # fmt: skip
    print(f"{len(jobs)} runs, {args.jobs} at a time, the cabinet at {AS_FOUND}")
    head = (
        "told dx dy yaw eye hx hz  hinge  door   deg  mean   max  off mm  moved   grip shift  "
        "turn  press  in mm  key  why it stopped"
    )
    print(head, flush=True)
    results = []
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, jobs):
            results.append(r)
            print(row(r), flush=True)
    print("\nsorted:\n" + head)
    for r in sorted(results, key=lambda r: (r["told"], r["eye"], r["adapt"])):
        print(row(r))


if __name__ == "__main__":
    main()
