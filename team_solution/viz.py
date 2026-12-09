"""
A live 3D view of what the door task and ``locate`` do, with Rerun (https://rerun.io): the
robot moving (live joints), the wrist D455 (where it was, its colour and depth images), the
depth cloud, the cabinet where the CAD has it (grey) and where it was found (green), the knob,
each stage's planned path, the fit's numbers over time, and a log. Pure Python, no ROS.

    python -m team_solution.locate --viz web          # then open the printed URL in a browser
    python -m team_solution.door --viz web
    ... --viz save:data/run.rrd                       # a file, for later: rerun data/run.rrd
    ... --viz spawn                                   # the native viewer (needs `rerun`)

Optional: ``pip install rerun-sdk`` (``make install-viz``). Without it, or without ``--viz``,
``Viz`` does nothing and costs nothing.

Entities: ``world`` is the robot's base frame (z up). ``world/robot`` the arm (our UR20
kinematics, drawn as thick lines; the tool's real shapes on the flange), ``world/cell`` the
table, ``world/cad`` the cabinet where the CAD has it, ``world/fit`` where it was found,
``world/camera`` the D455 at its last frame (``image``: colour and depth), ``world/cloud`` the
last depth cloud, ``world/plan/<stage>`` the cup's path of each stage, ``metrics/...`` numbers,
``log`` the task's messages.
"""

from __future__ import annotations

import logging
import socket
import sys
import threading
import time

import numpy as np

from team_solution.geometry import UR20_DH

log = logging.getLogger(__name__)

WEB_PORT, GRPC_PORT = 9090, 9876
GREY, GREEN, BLUE = (150, 150, 155, 90), (40, 200, 60, 140), (60, 120, 255, 160)
YELLOW, ORANGE, ARM = (255, 220, 0), (255, 140, 0), (110, 160, 210)
ARM_RADII = (0.075, 0.07, 0.06, 0.05, 0.045, 0.04)  # m, drawn: shoulder .. wrist 3


def free_port(port: int, tries: int = 20) -> int:
    """``port``, or the next one up that nothing listens on (e.g. 9090 taken on the hardware
    PC)."""
    for p in range(port, port + tries):
        with socket.socket() as s:
            try:
                s.bind(("0.0.0.0", p))
            except OSError:
                continue
            if p != port:
                log.info("3D view: port %d is taken, using %d", port, p)
            return p
    raise OSError(f"ports {port}-{port + tries - 1} are all taken")


def arm_points(joints) -> tuple[list[np.ndarray], np.ndarray]:
    """The arm as line segments (base frame), each DH step's offset ``d`` then length ``a``,
    and the flange (4x4)."""
    t, segments = np.eye(4), []
    for (a, alpha, d), q in zip(UR20_DH, joints, strict=True):
        ct, st, ca, sa = np.cos(q), np.sin(q), np.cos(alpha), np.sin(alpha)
        start = t[:3, 3].copy()
        mid = start + t[:3, 2] * d
        t = t @ np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        segments.append(np.array([start, mid, t[:3, 3]]))
    return segments, t


class Viz:
    """
    ``spec``: None (off), ``"web"`` / ``"web:<port>"`` (a web viewer this process serves),
    ``"save:<file.rrd>"``, ``"spawn"`` (native viewer), ``"connect[:<url>]"`` (a running
    viewer). Every method is a no-op when off.
    """

    def __init__(self, spec: str | None = None, app: str = "team_green") -> None:
        self.rr = None
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._follow: threading.Event | None = None
        self.cell = self.scene = None
        self.kind = None
        if not spec:
            return
        try:
            import rerun as rr
            import rerun.blueprint as rrb
        except ImportError:
            log.warning("--viz: rerun isn't installed (make install-viz); no 3D view")
            return
        kind, _, arg = spec.partition(":")
        if kind not in ("web", "save", "spawn", "connect"):
            raise ValueError(f"--viz {spec}: web[:port], save:<file>, spawn or connect[:url]")
        try:
            self._start(rr, rrb, app, kind, arg)
        except Exception as err:  # a view that won't start must not stop the run
            log.warning("--viz %s: no 3D view: %s", spec, err)
            return
        self.rr, self.kind = rr, kind

    @staticmethod
    def _start(rr, rrb, app: str, kind: str, arg: str) -> None:
        rr.init(app, default_blueprint=_blueprint(rrb))
        if kind == "web":
            uri = rr.serve_grpc(grpc_port=free_port(GRPC_PORT))
            port = free_port(int(arg) if arg else WEB_PORT)
            rr.serve_web_viewer(web_port=port, open_browser=False, connect_to=uri)
            data = uri.replace("127.0.0.1", "localhost").replace("+", "%2B")
            log.info("3D view: open http://localhost:%d/?url=%s", port, data)
        elif kind == "save":
            path = arg or "data/run.rrd"
            rr.save(path)
            log.info("3D view: recording to %s (open with: rerun %s)", path, path)
        elif kind == "spawn":
            rr.spawn()
        else:
            rr.connect_grpc(arg or None)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    @property
    def on(self) -> bool:
        return self.rr is not None

    def _now(self) -> None:
        self.rr.set_time("time", duration=time.monotonic() - self._t0)

    # ------------------------------------------------------------- the cell

    def setup(self, cell, cell_file=None) -> None:
        """The table, the cabinet where the CAD has it (grey), the tool on the flange; ``cell``:
        the CAD's ``DoorCell``, ``cell_file``: its ``door_cell.json`` (the scene's shapes)."""
        if not self.on:
            return
        from team_solution.door import CELL_FILE
        from team_solution.scene import CellScene

        rr = self.rr
        self.cell, self.scene = cell, CellScene.load(cell_file or CELL_FILE)
        world = self.scene.world(cell)
        rr.log("world/cell/table", self._mesh(world["table"], (180, 180, 185, 255)), static=True)
        rr.log("world/cad/cabinet", self._mesh(world["cabinet"], GREY), static=True)
        rr.log("world/cad/door", self._mesh(world["door"], GREY), static=True)
        for name, s in self.scene.tool.items():
            path = f"world/robot/flange/{name}"
            rr.log(path, rr.Transform3D(translation=s.pos, mat3x3=s.rot), static=True)
            if hasattr(s, "radius"):
                rr.log(path, rr.Cylinders3D(lengths=[s.length], radii=[s.radius],
                                            colors=[(40, 90, 170)]), static=True)  # fmt: skip
            else:
                rr.log(path, rr.Boxes3D(sizes=[s.size], colors=[(30, 30, 30)]), static=True)

    def cabinet(self, t=None, door_deg: float = 0.0, what: str = "found") -> None:
        """The cabinet where it was found (green; ``t``: 4x4, real = ``t`` @ CAD; None: the
        CAD's pose), its door at ``door_deg`` (blue), the knob (yellow)."""
        if not self.on or getattr(self, "scene", None) is None:
            return
        rr = self.rr
        t = np.eye(4) if t is None else np.asarray(t, float)
        world = self.scene.world(self.cell, t, door_deg)
        knob = self.cell.moved(t).knob
        with self._lock:
            self._now()
            rr.log("world/fit/cabinet", self._mesh(world["cabinet"], GREEN))
            rr.log("world/fit/door", self._mesh(world["door"], BLUE))
            rr.log("world/fit/knob", rr.Points3D([knob], radii=0.02, colors=[YELLOW],
                                                 labels=[f"knob ({what})"]))  # fmt: skip
            rr.log("metrics/door_deg", rr.Scalars(float(door_deg)))

    def _mesh(self, mesh, colour):
        return self.rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces,
                              albedo_factor=colour)  # fmt: skip

    # ------------------------------------------------------------- the robot

    def robot(self, joints) -> None:
        if not self.on:
            return
        rr = self.rr
        segments, flange = arm_points(joints)
        with self._lock:
            self._now()
            rr.log("world/robot/arm", rr.LineStrips3D(segments, radii=list(ARM_RADII),
                                                      colors=[ARM]))  # fmt: skip
            rr.log("world/robot/flange", rr.Transform3D(translation=flange[:3, 3],
                                                        mat3x3=flange[:3, :3]))  # fmt: skip
            for i, q in enumerate(joints):
                rr.log(f"metrics/joints/q{i + 1}", rr.Scalars(np.degrees(q)))

    def follow(self, hw, hz: float = 10.0) -> None:
        """Log ``hw.joints()`` ``hz`` times a second until ``stop``, in a thread."""
        if not self.on or self._follow is not None:
            return
        self._follow = stop = threading.Event()

        def run() -> None:
            while not stop.wait(1.0 / hz):
                try:
                    self.robot(hw.joints())
                except Exception as err:  # the view must never stop the task
                    log.debug("viz: joints: %s", err)

        threading.Thread(target=run, daemon=True, name="viz-follow").start()

    def stop(self) -> None:
        if self._follow is not None:
            self._follow.set()
            self._follow = None

    def hold(self, wait=None) -> None:
        """``web``: this process serves the view; keep it up until Enter (``wait(prompt)``,
        default ``input``) or Ctrl-C, to look it over after the task."""
        if self.kind != "web" or not sys.stdin.isatty():
            return
        try:
            (wait or input)("the 3D view is still served: Enter to quit > ")
        except (EOFError, KeyboardInterrupt):
            pass

    # ------------------------------------------------------------- the camera

    def camera(self, frame: dict, t_flange_cam, cloud=None) -> None:
        """The D455 where it took ``frame``, its colour and depth images, and ``cloud``."""
        if not self.on:
            return
        from team_solution.cabinet import frame_flange

        rr = self.rr
        t = frame_flange(frame) @ np.asarray(t_flange_cam, float)  # as the fit has it
        k = frame["intrinsics"]
        with self._lock:
            self._now()
            rr.log("world/camera", rr.Transform3D(translation=t[:3, 3], mat3x3=t[:3, :3]))
            rr.log("world/camera/image", rr.Pinhole(
                focal_length=[k["fx"], k["fy"]], principal_point=[k["cx"], k["cy"]],
                width=k["width"], height=k["height"], camera_xyz=rr.ViewCoordinates.RDF,
                image_plane_distance=0.3))  # fmt: skip
            rr.log("world/camera/image/rgb", rr.Image(np.asarray(frame["color"])))
            rr.log("world/camera/image/depth", rr.DepthImage(
                np.asarray(frame["depth"]), meter=1.0 / frame["depth_scale"]))  # fmt: skip
            if cloud is not None:
                rr.log("world/cloud", rr.Points3D(cloud, radii=0.003,
                                                  colors=[(200, 200, 200)]))  # fmt: skip

    def image(self, path: str, img) -> None:
        """A 2D image, e.g. the fit's overlay: ``images/<path>``."""
        if not self.on:
            return
        with self._lock:
            self._now()
            self.rr.log(f"images/{path}", self.rr.Image(np.asarray(img)))

    # ------------------------------------------------------------- plans, numbers, words

    def plan(self, name: str, waypoints, cup_length: float, colour=ORANGE) -> None:
        """The cup's tip along a stage (``waypoints``: joints)."""
        if not self.on:
            return
        tips = []
        for q in waypoints:
            f = arm_points(q)[1]
            tips.append(f[:3, 3] + f[:3, 2] * cup_length)
        key = "".join(c if c.isalnum() else "_" for c in name)
        with self._lock:
            self._now()
            self.rr.log(f"world/plan/{key}", self.rr.LineStrips3D(
                [tips], radii=0.004, colors=[colour], labels=[name]))  # fmt: skip
            self.rr.log(f"world/plan/{key}/waypoints", self.rr.Points3D(
                tips, radii=0.007, colors=[colour]))  # fmt: skip

    def stages(self, stages, colour=ORANGE) -> None:
        """``door.Stage``s: each one's cup path."""
        if self.on and self.cell is not None:
            for st in stages:
                self.plan(st.name, st.waypoints, self.cell.cup_length, colour)

    def fit(self, what: str, r: dict) -> None:
        """``locate.fit``'s result: the cabinet, and its numbers under ``metrics/fit``."""
        if not self.on:
            return
        self.cabinet(r["t"], what=what)
        for k in ("rms_mm", "inliers", "overlay_agree"):
            if k in r:
                self.scalar(f"fit/{k}", r[k])
        for k, v in r["shift"].items():
            if k.endswith("_m"):
                k, v = k[:-2] + "_mm", v * 1000
            self.scalar(f"fit/shift/{k}", v)

    def scalar(self, name: str, value: float) -> None:
        if not self.on:
            return
        with self._lock:
            self._now()
            self.rr.log(f"metrics/{name}", self.rr.Scalars(float(value)))

    def text(self, message: str, level: str = "INFO") -> None:
        if not self.on:
            return
        with self._lock:
            self._now()
            self.rr.log("log", self.rr.TextLog(message, level=level))


def _blueprint(rrb):
    """The 3D view on the left; the camera, the fit's overlay and the numbers on the right."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="cell"),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/camera/image", name="D455"),
                rrb.Spatial2DView(origin="images", name="fit overlay"),
                rrb.TimeSeriesView(origin="metrics/fit", name="fit"),
                rrb.TextLogView(origin="log", name="log"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


class VizLogHandler(logging.Handler):
    """The task's log lines into the view's ``log``."""

    def __init__(self, viz: Viz) -> None:
        super().__init__(logging.INFO)
        self.viz = viz

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.viz.text(record.getMessage(), record.levelname)
        except Exception:  # never let the view break the task
            pass
