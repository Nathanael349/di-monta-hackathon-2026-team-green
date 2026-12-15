"""
The cell in MuJoCo behind the hardware server's HTTP interface. Desk only.

    python -m mujoco_cell                 window + server on http://localhost:8081
    python -m mujoco_cell --door 90       start with the door open
    python -m mujoco_cell --headless      no window (tests, remote PCs)

Anything that talks to the hardware server talks to this instead, unchanged:
``HardwareClient("http://localhost:8081")``, ``make run URL=http://localhost:8081``, and MoveIt
through ``make ros-mujoco``. Checks and refusals are SimHardware's, the same as the server's.
Motions take their real time and are shown in the window; ``hw.rgbd()`` renders the D455.
``--cabinet DX DY YAW [LEAN_AWAY LEAN_X]`` moves the cabinet away from where the CAD (and
``door_cell.json``) has it; ``--depth-noise`` adds noise to the depth. Suction:
``hw.gripper("close")`` switches the vacuum on (tool output 0), ``"open"`` off. With the vacuum
on, the cup grips the door when it comes within reach of it. The door is latched until the top
of its knob is pushed in. ``state()["door"]`` is the simulated truth.
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np

from mujoco_cell import team_parts as tp
from mujoco_cell import world as w
from team_solution.geometry import fk
from team_solution.hw_client import HardwareError
from team_solution.sim_hw import SimHardware, _dist, _duration, _refuse

PORT = 8081
# mm: the bar this near the fingers' centre is gripped (both pads on it); further, one finger
# meets it first and both stop (the 2FG7's fingers move together): pressed, not held
TWOFG_CENTRED = 1.0  # mm: closer, the fingers centre the bar (assumed: the arm gives a little)
FPS = 60


class MujocoHardware(SimHardware):
    """SimHardware whose motions play out in a MuJoCo world (``loop`` must be running)."""

    def __init__(self, model, data, t_flange_cam=None, points=None, depth_noise=0.0) -> None:
        self.twofg = w.has(model, "geom", "finger_a")  # else the ECBPi
        gripper = {
            "enabled": True,
            "type": "digital_output",  # the ECBPi's vacuum, switched by a tool output
            "output": "tool",
            "pin": 0,
            "close_value": True,
            "settle_s": 0.3,
        }
        if self.twofg:  # as on the cell: SimHardware's 2FG7, its readings offset (world.TWOFG_*)
            gripper = {**gripper, "type": "twofg", "force_default": 40, "force_max": 80,
                       "speed_default": 50, "settle_s": 0.5}  # fmt: skip
        config = {
            "gripper": gripper,
            "camera": {
                "mount": "wrist",
                "width": w.INTRINSICS["width"],
                "height": w.INTRINSICS["height"],
            },  # fmt: skip
        }
        super().__init__(config=config, points=points, realtime=False)
        self.model, self.data = model, data
        self.arm = w.arm_qpos_index(model)
        self.arm_dof = [int(model.joint(n).dofadr[0]) for n in w.ARM_JOINTS]
        self.t_flange_cam = w.hand_eye() if t_flange_cam is None else np.asarray(t_flange_cam)
        self.lock = threading.Lock()
        self._plan = None  # (times from 0, positions) for the next _arrive
        self._motion = None  # (times, positions, start time, done event) being played
        self._stop = threading.Event()
        self._renders: queue.Queue = queue.Queue()
        self.running = threading.Event()  # set while `loop` runs
        self.latch = w.Latch(model)
        # the latch on the table (--base-latch), if built
        self.base_latch = w.BaseLatch(model) if w.has(model, "body", "latch_block") else None
        # the team's tools and the module (build's team_parts): the nut and module jobs' rules
        self.tools = tp.TeamTools(model) if w.has(model, "body", "screw_remover") else None
        self.rate = 1.0  # simulated seconds per real second (tests run faster)
        self.vacuum = False
        self.depth_noise = depth_noise  # m at 1 m, growing with the distance squared (D455-like)
        self._rng = np.random.default_rng()
        # the hand-eye the server reports, off from the camera's true mount by this (camera
        # frame): the robot's vision was 17 mm off sideways on 10.12., cause unknown. The image
        # is rendered from the true mount
        self.eye_error = np.eye(4)
        self.squeeze = np.zeros(3)  # N, on the tool: a finger pressing the bar off-centre
        self.data.qpos[self.arm] = self.q
        mujoco.mj_forward(model, data)

    # ------------------------------------------------------------- the server's rules

    def _busy(self) -> None:
        if self._motion is not None:
            raise _refuse("busy: another motion is running", 409)

    def move_joints(self, *a, **k):
        self._busy()
        return super().move_joints(*a, **k)

    def move_posture(self, *a, **k):
        self._busy()
        return super().move_posture(*a, **k)

    def move_path(self, waypoints, speed=None, acc=None, blend=0.0, wait: bool = True):
        self._busy()
        v, a = self._speed(speed, acc, linear=False)
        times, q, t = [0.0], [list(self.q)], 0.0
        for wp in waypoints or []:
            t += max(_duration(_dist(q[-1], wp), v, a), 1e-3)
            times.append(t)
            q.append(list(wp))
        self._plan = (times, q)
        return super().move_path(waypoints, speed, acc, blend, wait)

    def run_trajectory(self, times, positions, wait: bool = True):
        self._busy()
        self._plan = ([t - times[0] for t in times], [list(p) for p in positions])
        return super().run_trajectory(times, positions, wait)

    def stop(self) -> None:
        super().stop()
        self._stop.set()

    def state(self) -> dict:
        s = super().state()
        s["backend"], s["busy"] = "mujoco", self._motion is not None
        s["door"] = self.door()
        s["tcp_force"] = self.tcp_force()
        return s

    def tcp_force(self) -> list[float]:
        """As the robot's ``tcp_force``: the force and torque (N, N m; base frame) the world puts
        on the tool: the held knob and the tool's contacts. The robot's own estimate also
        drifts some 30 N in slow moves (``payload_kg`` 0): watch changes, not values."""
        m, d = self.model, self.data
        f = np.zeros(6)
        with self.lock:
            if self.twofg and d.eq_active[m.equality("grip").id]:
                f += self._weld_wrench()
            tool = m.body("tool0").id
            flange = d.body("tool0").xpos
            c6 = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if tool not in (b1, b2):
                    continue
                mujoco.mj_contactForce(m, d, i, c6)
                fw = c.frame.reshape(3, 3).T @ c6[:3]  # on geom2, world frame
                fw = fw if b2 == tool else -fw
                f[:3] += fw
                f[3:] += np.cross(c.pos - flange, fw)  # about the flange, as the weld's
            if self.twofg and np.any(self.squeeze):
                f[:3] += self.squeeze
                f[3:] += np.cross(d.site("tcp").xpos - flange, self.squeeze)
        return [round(float(v), 2) for v in f]

    def _weld_wrench(self) -> np.ndarray:
        """The grip weld's force and torque on the tool (world frame)."""
        m, d = self.model, self.data
        e = m.equality("grip").id
        eq = mujoco.mjtConstraint.mjCNSTR_EQUALITY
        rows = [i for i in range(d.nefc) if d.efc_type[i] == eq and d.efc_id[i] == e]
        out = np.zeros(6)
        if len(rows) >= 6:  # the weld's 3 + 3 rows: translation, then rotation (world frame);
            # J = J_tool0 - J_knob: +f on the tool (it was -f: the knob's; the door pulled out by
            # the knob read outwards, as the probe showed: knob.probe)
            out[:] = d.efc_force[rows[:6]]
        return out

    def _slip(self) -> None:
        """The fingers hold the knob by friction along their pads (``TWOFG_PAD_MU``): pulled
        along the gripper's axis harder than that, it slips out and they close on nothing.
        Across the pads the bar is held by their faces: turning it is no slip."""
        m, d = self.model, self.data
        if not (self.twofg and self.gripper_holding):
            return
        e = m.equality("grip").id
        if not d.eq_active[e]:
            return
        z = d.body("tool0").xmat.reshape(3, 3)[:, 2]
        hold = 2 * w.TWOFG_PAD_MU * abs(self.gripper_force_n)
        if abs(float(self._weld_wrench()[:3] @ z)) > hold:
            # out it goes: the fingers stay where they are, a little closer (REAL: the reading
            # fell 56.2 -> 54.4 mm and grip_detected went False, the fingers round the bar)
            self._weld(False)
            self.gripper_holding, self.gripper_force_n = False, 0
            self.gripper_width_mm -= 1.5

    def door(self) -> dict:
        """The simulated truth: door and knob angles (deg), latched, keyed (the knob pushed in
        too far: only a key opens it), how far the knob is pushed in (now, most), gripped by the
        cup, held by the fingers; with the latch on the table, its state (``BaseLatch.state``)."""
        m, d = self.model, self.data
        with self.lock:
            out = {
                "deg": round(float(np.degrees(d.qpos[self.latch.door])), 2),
                "knob_deg": round(float(np.degrees(d.qpos[self.latch.knob])), 2),
                "locked": self.latch.locked(d),
                "keyed": self.latch.keyed,
                "knob_in_mm": round(1000 * self.latch.pushed_in(d), 2),
                "knob_in_most_mm": round(1000 * self.latch.deepest, 2),
                "gripped": bool(d.eq_active[m.equality("suction").id]),
                "held": bool(self.twofg and d.eq_active[m.equality("grip").id]),
            }
            if self.base_latch is not None:
                out["base_latch"] = self.base_latch.state(d)
            if self.tools is not None:
                out["tools"] = self.tools.state(d)
            return out

    def gripper(self, *a, **k) -> dict:
        if not self.twofg:
            r = super().gripper(*a, **k)
            self.vacuum = self.gripper_state()["closed"]
            with self.lock:
                w.suction(self.model, self.data, self.vacuum)
            return r
        with self.lock:
            got = self._between_fingers()  # the bar's width and offset (mm), or None
            knob = got is not None
            stem = None
            if got is None and self.tools is not None:  # the screw remover's stem
                got = stem = self.tools.between_fingers(self.data, self.data.site("tcp"))
            bar, off = got if got else (None, 0.0)
            # the fingers move together: off-centre, the near one meets the bar first and both
            # stop, the gap the bar's width + twice the offset (REAL 10.12.: off-centre, 53.2 mm
            # read and 25 N sideways)
            wide = 2 * abs(off) if abs(off) > TWOFG_CENTRED else 0.0  # closer: it centres it
            self.part_width_mm = None if bar is None else bar + wide + w.TWOFG_READING
        r = super().gripper(*a, **k)
        with self.lock:
            w.set_fingers(self.model, (self.gripper_width_mm - w.TWOFG_READING) / 1000)
            centred = abs(off) <= TWOFG_CENTRED
            self.squeeze = np.zeros(3)
            if self.gripper_holding and not centred:  # pressed by one finger, not held
                x = self.data.site("tcp").xmat.reshape(3, 3)[:, 0]
                self.squeeze = np.sign(off) * abs(self.gripper_force_n) * x  # towards the bar
            self._weld(self.gripper_holding and centred and knob)
            if self.tools is not None:
                self.tools.grip(self.data, bool(self.gripper_holding and stem is not None))
        return r

    def _between_fingers(self) -> tuple[float, float] | None:
        """The knob's bar, if it is between the fingers so that they'd close on its sides: its
        width across them (mm, real: the bar's rounded edges, ``knob.grip_mm``) and its centre's
        offset from theirs along the closing direction (mm, + the tool's x); else None (they close
        on nothing)."""
        m, d = self.model, self.data
        if not w.has(m, "geom", "knob_disc"):
            return None
        d.qpos[self.arm] = self.q  # where the arm has arrived: the loop may be a frame behind
        mujoco.mj_kinematics(m, d)
        tcp = d.site("tcp")
        r_t = tcp.xmat.reshape(3, 3)
        bar = d.geom("knob")
        g = bar.xmat.reshape(3, 3)  # x: the bar's width, y: its length, z: along the axis
        size = 2 * m.geom_size[m.geom("knob").id]
        rel = r_t.T @ (bar.xpos - tcp.xpos)
        bw, bd = size[0] + size[2], size[2]  # the box is the bar less its round edges
        size = np.array([bw, size[1], bd])
        across = abs(float(r_t[:, 0] @ g[:, 0]))  # the bar's width against the closing x
        width = (bw - bd) * across + bd  # its extent along x: a box between two cylinders
        pad = w.TWOFG_FINGER[2] - (w.TWOFG_TIP - w.TWOFG_TCP)  # pads' reach behind the TCP
        ok = (across > np.cos(np.radians(15))
              and abs(rel[0]) < (w.TWOFG_OPEN - width) / 2  # each side inside a finger
              and abs(rel[1]) < (size[1] + w.TWOFG_FINGER[1]) / 2 - 0.004  # 4 mm of pad on it
              and rel[2] - size[2] / 2 < w.TWOFG_TIP - w.TWOFG_TCP - 0.003  # tips past its front
              and rel[2] + size[2] / 2 > -pad)  # fmt: skip
        return (width * 1000, float(rel[0]) * 1000) if ok else None

    def _weld(self, on: bool) -> None:
        """The knob held by the fingers (welded to tool0 where it is), or let go."""
        m, d = self.model, self.data
        e = m.equality("grip").id
        if on and not d.eq_active[e]:
            mujoco.mj_kinematics(m, d)
            t, k = d.body("tool0"), d.body("knob")
            r1 = t.xmat.reshape(3, 3)
            m.eq_data[e, :3] = 0.0
            m.eq_data[e, 3:6] = r1.T @ (k.xpos - t.xpos)
            m.eq_data[e, 6:10] = w.quat(r1.T @ k.xmat.reshape(3, 3))
            m.eq_data[e, 10] = 1.0
        d.eq_active[e] = int(on)
        # held, the weld is the grip: the pads' contacts with the bar (at 0 distance) would fight
        # it (one finger pressed 40 N, turning swapped it to the other: 58 N). Not held, the
        # fingers touch (the task feels the knob's face with them)
        for g in ("finger_a", "finger_b"):
            i = m.geom(g).id
            m.geom_contype[i] = m.geom_conaffinity[i] = 0 if on else 1

    def info(self) -> dict:
        i = super().info()
        if self.twofg:
            i.update(backend="mujoco", tcp_tip_z=w.TWOFG_TCP, gripper={"type": "onrobot 2FG7"})
        else:
            i.update(backend="mujoco", tcp_tip_z=w.TCP_Z, gripper={"type": "schmalz ECBPi 12"})
        return i

    # ------------------------------------------------------------- motion

    def _arrive(self, goal, duration: float) -> dict:
        plan, self._plan = self._plan, None
        if plan is None:
            plan = ([0.0, max(duration, 1e-3)], [list(self.q), [float(v) for v in goal]])
        if self.running.is_set():
            done = threading.Event()
            self._stop.clear()
            self._motion = (plan[0], plan[1], time.monotonic(), done)
            done.wait()
            stopped = self._stop.is_set()
        else:  # no loop (tests): arrive at once
            self.q, stopped = [float(v) for v in plan[1][-1]], False
        self.last_result = {
            "status": "stopped" if stopped else "arrived",
            "reason": "stop" if stopped else None,
            "message": "",
            "duration_s": round(plan[0][-1], 3),
            "final_joints": list(self.q),
            "final_tcp_posture": self.tcp_posture(),
            "urscript": "(mujoco: nothing sent)",
        }
        return self.last_result

    def tick(self) -> None:
        """Advance the motion being played: called by `loop`."""
        motion = self._motion
        if motion is None:
            return
        times, positions, start, done = motion
        t = (time.monotonic() - start) * self.rate
        p = np.asarray(positions)
        self.q = [float(np.interp(t, times, p[:, j])) for j in range(6)]
        if t >= times[-1] or self._stop.is_set():
            if t >= times[-1]:
                self.q = [float(v) for v in positions[-1]]
            self._motion = None
            done.set()

    # ------------------------------------------------------------- camera

    def rgbd(self) -> dict:
        if not self.running.is_set():
            raise _refuse("camera: the simulation loop is not running", 409)
        reply: queue.Queue = queue.Queue()
        self._renders.put(reply)
        color, depth = reply.get(timeout=10)
        lo, hi = w.DEPTH_RANGE
        if self.depth_noise:
            depth = depth + self._rng.normal(0.0, 1.0, depth.shape) * self.depth_noise * depth**2
        depth_mm = np.where((depth > lo) & (depth < hi), depth * 1000, 0).astype(np.uint16)
        return {
            "color": color,
            "depth": depth_mm,
            "depth_scale": 0.001,
            "intrinsics": dict(w.INTRINSICS, model="none", distortion=[0.0] * 5),
            "joints": list(self.q),
            "tcp_posture": self.tcp_posture(),
            "flange_posture": fk(self.q),
            "camera_mount": "wrist",
            "extrinsics": (self.t_flange_cam @ self.eye_error).tolist(),  # true, unless told
            "timestamp": time.time(),
        }

    # ------------------------------------------------------------- the loop

    def loop(self, viewer=None, until: threading.Event | None = None) -> None:
        """Main thread: play motions, step the door's physics, render frames, update the window."""
        m, d = self.model, self.data
        renderer = None
        self.running.set()
        try:
            while (viewer is None or viewer.is_running()) and not (until and until.is_set()):
                t0 = time.monotonic()
                q0 = np.asarray(self.q, float)
                self.tick()
                q1 = np.asarray(self.q, float)
                steps = max(1, round(self.rate / FPS / m.opt.timestep))  # rate may change
                vel = (q1 - q0) / (steps * m.opt.timestep)
                with self.lock:
                    # the arm is kinematic: moved smoothly through the frame (at its velocity), so
                    # what it holds isn't jolted (a jump a frame, at a high rate, made it slip)
                    for k in range(steps):
                        d.qpos[self.arm] = q0 + (k + 1) / steps * (q1 - q0)
                        d.qvel[self.arm_dof] = vel
                        mujoco.mj_step(m, d)
                        self.latch.step(d)
                        if self.base_latch is not None:
                            self.base_latch.step(d)
                        if self.tools is not None:
                            self.tools.step(d, m.opt.timestep)
                        self._slip()
                    if not self.twofg:
                        w.suction(m, d, self.vacuum)
                    # at its velocity, not 0: tcp_force is read from this state, and a held door
                    # moving against a still tool read as a force (the weld's damping: ~45 N at
                    # 3 deg/s, as if the door were braked)
                    d.qpos[self.arm], d.qvel[self.arm_dof] = self.q, vel
                    mujoco.mj_forward(m, d)
                while not self._renders.empty():
                    if renderer is None:
                        renderer = mujoco.Renderer(m, w.INTRINSICS["height"], w.INTRINSICS["width"])
                    renderer.update_scene(d, "d455")
                    color = renderer.render().copy()
                    renderer.enable_depth_rendering()
                    renderer.update_scene(d, "d455")
                    depth = renderer.render().copy()
                    renderer.disable_depth_rendering()
                    self._renders.get().put((color, depth))
                if viewer is not None:
                    with viewer.lock():
                        viewer.sync()
                time.sleep(max(0.0, 1 / FPS - (time.monotonic() - t0)))
        finally:
            self.running.clear()


# ---------------------------------------------------------------- HTTP


def make_handler(hw: MujocoHardware):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # quiet: hw_bridge polls /api/state at 20 Hz
            pass

        def _send(self, status: int, payload, raw: bool = False) -> None:
            body = payload if raw else json.dumps(payload).encode()
            self.send_response(status)
            kind = "application/octet-stream" if raw else "application/json"
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _run(self, call) -> None:
            try:
                result = call()
            except HardwareError as err:
                self._send(err.status, {"detail": err.detail})
            except (KeyError, TypeError, ValueError) as err:
                self._send(422, {"detail": f"bad request: {err}"})
            else:
                if isinstance(result, bytes):
                    self._send(200, result, raw=True)
                else:
                    self._send(200, result)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            routes = {
                "/api/state": hw.state,
                "/api/info": hw.info,
                "/api/points": hw.points,
                "/api/motion": hw.motion,
                "/api/gripper": hw.gripper_state,
                "/api/camera/rgbd": lambda: _npz(hw.rgbd()),
            }
            if self.path not in routes:
                return self._send(404, {"detail": f"no {self.path}"})
            self._run(routes[self.path])

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"{}")
            p = self.path
            if p == "/api/move/joints":
                call = lambda: hw.move_joints(b["joints"], b.get("speed"), b.get("acc"))  # noqa: E731
            elif p == "/api/move/posture":
                call = lambda: hw.move_posture(  # noqa: E731
                    b["posture"], b.get("linear", False), b.get("speed"), b.get("acc")
                )
            elif p == "/api/move/path":
                call = lambda: hw.move_path(  # noqa: E731
                    b["waypoints"], b.get("speed"), b.get("acc"), b.get("blend", 0.0)
                )
            elif p == "/api/move/trajectory":
                call = lambda: hw.run_trajectory(b["times"], b["positions"])  # noqa: E731
            elif p.startswith("/api/points/") and p.endswith("/go"):
                call = lambda: hw.go_to_point(p.split("/")[3], b.get("speed"))  # noqa: E731
            elif p == "/api/gripper":
                call = lambda: hw.gripper(**b)  # noqa: E731
            elif p == "/api/stop":
                call = lambda: hw.stop() or {"status": "stopped"}  # noqa: E731
            else:
                return self._send(404, {"detail": f"no {p}"})
            if b.get("wait") is False:  # the server returns at once; the result is /api/motion
                threading.Thread(target=self._quiet, args=(call,), daemon=True).start()
                return self._send(200, {"status": "started"})
            self._run(call)

        @staticmethod
        def _quiet(call) -> None:
            try:
                call()
            except HardwareError:
                pass

    return Handler


def _npz(frame: dict) -> bytes:
    meta = {k: v for k, v in frame.items() if k not in ("color", "depth")}
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(json.dumps(meta)), color=frame["color"], depth=frame["depth"])
    return buf.getvalue()


def serve(hw: MujocoHardware, port: int = PORT) -> ThreadingHTTPServer:
    """Start the HTTP server in a background thread; ``hw.loop`` must run in the main thread."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(hw))  # this PC only
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def add_cabinet_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cabinet", nargs="+", type=float, default=[0.0, 0.0, 0.0],
                    metavar="DX DY YAW [LEAN_AWAY LEAN_X]",
                    help="move the cabinet from where the CAD has it: m, m, deg [, deg, deg]: "
                         "world.cabinet_offset")  # fmt: skip
    ap.add_argument("--hinge", nargs=2, type=float, default=[0.0, 0.0], metavar="DX DZ",
                    help="the door's hinge moved from the CAD's, the shut door kept (m: "
                         "towards the knob, out of its front): build's hinge_shift")  # fmt: skip
    ap.add_argument("--depth-noise", type=float, default=0.0,
                    help="depth noise, m at 1 m (grows with distance squared)")  # fmt: skip
    ap.add_argument(
        "--knob",
        nargs="*",
        type=float,
        metavar="DX DY",
        help="the T-handle lock and the 2FG7 (team_solution.knob's cell); DX DY: the "
        "knob moved from where the task thinks (m, towards the free edge, up)",
    )
    ap.add_argument("--aruco", nargs="?", type=float, const=w.ARUCO["below"], metavar="BELOW",
                    help="an ArUco marker (world.ARUCO) on the door's edge, BELOW m under the "
                         "knob (team_solution.knob_workflow)")  # fmt: skip
    ap.add_argument("--base-latch", action="store_true",
                    help="the latch on the robot's table that catches the door open "
                         "(world.BASE_LATCH_*; team_solution.latch_workflow)")  # fmt: skip


def knob_cell(knob) -> dict:
    """``world.build``'s arguments for ``--knob [DX DY]`` (None: the door task's cell)."""
    if knob is None:
        return {}
    return {"lock": "thandle", "gripper": "2fg7", "knob_shift": (list(knob) + [0.0, 0.0])[:2]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mujoco_cell", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--door", type=float, default=0.0, help="door angle at the start, deg")
    ap.add_argument("--points", help="taught points (.json/.yaml), for hw.go_to_point")
    ap.add_argument("--headless", action="store_true", help="no window")
    add_cabinet_args(ap)
    args = ap.parse_args(argv)

    model, data = w.build(door_deg=args.door, cabinet=w.cabinet_offset(*args.cabinet),
                          hinge_shift=args.hinge, **knob_cell(args.knob),
                          aruco=None if args.aruco is None else {"below": args.aruco},
                          base_latch=args.base_latch)  # fmt: skip
    hw = MujocoHardware(model, data, points=args.points, depth_noise=args.depth_noise)
    server = serve(hw, args.port)
    url = f"http://localhost:{args.port}"
    print(f"MuJoCo cell on {url}  (Ctrl-C or close the window to stop)", flush=True)
    print(f"  MoveIt: make ros-mujoco    task: make run URL={url}", flush=True)
    try:
        if args.headless:
            hw.loop()
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.lookat[:] = [0.0, -0.7, 0.2]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.4, 60, -20
                hw.loop(viewer)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
