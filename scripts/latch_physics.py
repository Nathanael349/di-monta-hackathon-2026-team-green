"""
Physics of the self-closing door and the sprung floor catch, in MuJoCo. `make latch`.

Each test: something (the robot) opens the door slowly past the catch and lets go; the door's
closing torque swings it back. Then the socket pushes on the nut. Does the door stay put?

There is no stop behind the door: the machine does not always stand the same way, so a stop
cannot be placed. A push on the nut stronger than the closing torque opens the door further;
it comes back to the catch when the push ends.

The closing force, door mass, friction and catch size are ASSUMPTIONS: put in what you measure.
A rigid, exactly placed catch is assumed; real prints flex and sit a few mm off.

    python scripts/latch_physics.py            table over closing forces and catch shapes
    python scripts/latch_physics.py --view     watch one case
"""

from __future__ import annotations

import argparse
import threading
import time

import mujoco
import numpy as np

DOOR_W, DOOR_T, DOOR_H, DOOR_Z = 0.605, 0.065, 1.68, 0.235  # measured
DOOR_MASS = 25.0  # kg, assumed
CATCH_R = DOOR_W - 0.15  # from the hinge: well in, so a machine 10 cm off still meets it
CATCH_L, CATCH_H = 0.07, 0.05  # wedge length and height
NUT_R, SOCKET_PUSH = 0.155, 40.0  # push on the nut while unscrewing: N, assumed
RELEASE = 93.0  # degrees: where the robot lets go (the catch is at 90)


def model(overlap: float, spring: float, skew: float = 0.0) -> mujoco.MjModel:
    """
    `overlap`: how far the catch reaches above the door's bottom edge. `spring`: Nm at rest.
    `skew`: degrees the catch is turned against the door (the machine stands differently).
    """
    pivot_z = DOOR_Z + overlap - CATCH_H
    w = 0.025  # half width of the wedge
    vertices = [v for x in (-w, w) for v in (x, 0, 0, x, CATCH_L, 0, x, CATCH_L, CATCH_H)]
    stiffness = spring / 0.5  # preloaded: 0.5 rad of wind-up when the catch is up
    return mujoco.MjModel.from_xml_string(f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.001" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset><mesh name="wedge" vertex="{" ".join(map(str, vertices))}"/></asset>
  <worldbody>
    <light pos="0.5 -1 2" dir="-0.2 0.5 -1"/>
    <geom type="plane" size="2 2 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="door">
      <joint name="door" type="hinge" axis="0 0 1" damping="1" range="0 2.1"/>
      <geom name="door" type="box" size="{DOOR_T / 2} {DOOR_W / 2} {DOOR_H / 2}" mass="{DOOR_MASS}"
            pos="{DOOR_T / 2} {-DOOR_W / 2} {DOOR_Z + DOOR_H / 2}" rgba="0.2 0.25 0.3 0.7"/>
    </body>
    <body name="catch" pos="{CATCH_R} {-CATCH_L - 0.002} {pivot_z}" euler="0 0 {np.radians(skew)}">
      <joint name="catch" type="hinge" axis="1 0 0" range="-0.8 0" damping="0.02"
             stiffness="{stiffness}" springref="0.5" solreflimit="0.004 1"/>
      <geom type="mesh" mesh="wedge" mass="0.05" friction="0.35" rgba="1 0.55 0.1 1"/>
    </body>
  </worldbody>
</mujoco>""")


def run(closing_n: float, overlap: float, spring: float, skew: float = 0.0, viewer=None) -> dict:
    """`closing_n`: force that holds the door at its free edge (what a luggage scale reads)."""
    m = model(overlap, spring, skew)
    d = mujoco.MjData(m)
    closing = closing_n * DOOR_W  # Nm
    door = m.jnt_qposadr[m.joint("door").id]
    d.qpos[door] = np.radians(75)
    speed = 0.1  # rad/s: the handle at 6 cm/s
    push_peak, t = 0.0, 0.0
    opening = (np.radians(RELEASE) - np.radians(75)) / speed

    def step(torque: float) -> None:
        d.qfrc_applied[m.jnt_dofadr[m.joint("door").id]] = torque
        mujoco.mj_step(m, d)
        if viewer is not None and int(d.time * 1000) % 16 == 0:
            viewer.sync()
            time.sleep(0.016)

    while t < opening:  # the robot holds the handle and moves it
        want = np.radians(75) + speed * t
        robot = 800 * (want - d.qpos[door]) + 150 * (speed - d.qvel[0]) + closing
        if t > 0.5:  # after the start-up jolt
            push_peak = max(push_peak, (robot - closing) / DOOR_W)
        step(robot - closing)
        t += m.opt.timestep
    for _ in range(3000):  # let go
        step(-closing)
    rest = float(np.degrees(d.qpos[door]))
    furthest = rest
    for _ in range(1500):  # the socket pushes on the nut
        step(-closing + SOCKET_PUSH * NUT_R)
        furthest = max(furthest, float(np.degrees(d.qpos[door])))
    for _ in range(5000):  # push ends: back to the catch?
        step(-closing)
        furthest = max(furthest, float(np.degrees(d.qpos[door])))
    back = float(np.degrees(d.qpos[door]))
    return {
        "held": 86 < rest < 93 and 86 < back < 93,
        "rest": rest,
        "drift": furthest - rest,
        "extra_push": push_peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="watch one case")
    parser.add_argument("--force", type=float, default=20.0, help="closing force at the edge, N")
    parser.add_argument("--overlap", type=float, default=0.02, help="catch above door bottom, m")
    parser.add_argument("--spring", type=float, default=0.1, help="catch spring, Nm")
    args = parser.parse_args()

    if args.view:
        import mujoco.viewer

        m = model(args.overlap, args.spring)
        d = mujoco.MjData(m)
        with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:] = [CATCH_R, 0, 0.25]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, 180, -10
            while v.is_running():
                replay(args, m, d, v)
        for thread in threading.enumerate():
            if thread is not threading.current_thread() and not thread.daemon:
                thread.join()
        return

    print("closing force | overlap | catch skew | result")
    for force in (5, 10, 20, 40, 80):
        for overlap in (0.01, 0.02, 0.03):
            for skew in (0, 10):
                r = run(force, overlap, args.spring, skew)
                if not r["held"]:
                    verdict = "NOT held"
                elif r["drift"] < 0.5:
                    verdict = "holds, stays still when the nut is pushed"
                else:
                    cm = NUT_R * np.radians(r["drift"]) * 100
                    verdict = f"holds, but the nut push moves the nut {cm:.0f} cm"
                print(
                    f"{force:10.0f} N  | {overlap * 100:4.0f} cm | {skew:6.0f} deg | {verdict};"
                    f" opening {r['extra_push']:.0f} N extra"
                )


def replay(args, m, d, viewer) -> None:
    """One case on the shown model, at real speed."""
    mujoco.mj_resetData(m, d)
    closing = args.force * DOOR_W
    d.qpos[0] = np.radians(75)
    start = time.time()
    while viewer.is_running() and d.time < 8:
        if d.time < np.radians(RELEASE - 75) / 0.1:
            want = np.radians(75) + 0.1 * d.time
            d.qfrc_applied[0] = 800 * (want - d.qpos[0]) + 150 * (0.1 - d.qvel[0])
        elif 5.5 < d.time < 7:
            d.qfrc_applied[0] = -closing + SOCKET_PUSH * NUT_R
        else:
            d.qfrc_applied[0] = -closing
        mujoco.mj_step(m, d)
        if int(d.time * 1000) % 16 == 0:
            viewer.sync()
            time.sleep(max(0.0, d.time - (time.time() - start)))


if __name__ == "__main__":
    main()
