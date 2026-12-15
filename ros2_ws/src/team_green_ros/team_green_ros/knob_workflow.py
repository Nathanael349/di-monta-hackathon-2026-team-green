"""
knob_workflow: ``team_solution.knob_workflow`` (marker -> face -> wrist 3 round -> the knob ->
grip, turn, open) with what it is doing shown in RViz (``config/workflow.rviz``, started by
``make knob-workflow``). Same arguments as ``python -m team_solution.knob_workflow``.

    make knob-workflow URL=http://localhost:8080 WORKFLOW_ARGS="--confirm --scale 0.1"
    make latch-sim-rviz                          (``--latch``: ``team_solution.latch_workflow``)

- ``/joint_states``: the arm, from the server (10 Hz), for the robot model;
- ``/workflow/tcp`` (Marker): the TCP (between the pads) where the joints put it, a red sphere
  (10 Hz): it should run along the cyan path;
- ``/workflow/cloud`` (PointCloud2, ``base``): the whole depth, coloured: ICP's frames and
  the last look's, only within ``LOOK_RANGE`` of the camera (the face is nearer than the
  D455's 0.4 m: what it reads at a look is what lies beyond, e.g. the floor in the sim);
- ``/workflow/markers`` (``base``; the steps go to the terminal): ICP's depth
  (grey points), the cabinet's CAD where ICP puts it (``icp_cad``, pink points), its face and
  knob (magenta), or the marker and the face's normal (blue); the rough knob before the search
  (``rough``: magenta disc, the search's circle); each look's knob (yellow); the knob agreed
  (green, its axis); the hinge where the CAD puts it from the knob (magenta) and the knob's arc
  as the door opens (orange); while it opens, the hinge where the force puts it (``hinge_fit``,
  green) and the knob's way on about it (``plan``, green arc); the motion running (cyan, the
  TCP's path) and the ones before (grey); ``--latch``: the door's inner face from the latch's
  marker (``inner``, blue) and the TCP square to it;
- ``/workflow/labels`` (``base``): short labels at what they name (RViz: off by default);
- ``/workflow/camera`` (Image): each look, annotated (the marker, the search, the disc found).

It reaches the robot only through the hardware server (``HardwareClient``).
"""

from __future__ import annotations

import logging
import sys
import threading

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from team_green_ros.d455_view import cloud_msg, frame_cloud
from team_solution import knob
from team_solution import knob_workflow as kw
from team_solution.door import DoorCell
from team_solution.geometry import fk_matrix
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.joint_trajectory import JOINT_NAMES

log = logging.getLogger(__name__)
FRAME = "base"  # the controller's Base (our poses); the URDF's base_link is turned 180 deg
PAST = 40  # motions kept, grey
BLUE, YELLOW, RED = (0.2, 0.5, 1, 1), (1, 0.85, 0.1, 0.9), (1, 0.1, 0.1, 1)
GREEN, MAGENTA, ORANGE = (0.15, 0.9, 0.25, 1), (0.95, 0.2, 0.9, 0.9), (1, 0.55, 0.1, 0.9)
CYAN, GREY = (0.1, 0.9, 0.95, 1), (0.6, 0.6, 0.6, 0.5)
PINK, ROUGH = (1.0, 0.6, 0.85, 0.35), (0.95, 0.2, 0.9, 0.25)
LABEL = (0, 0, 0.02)  # m: a label's text height; labels sit at what they name
TCP_BALL = 0.02  # m: the TCP's sphere
CAD_VOXEL = 0.03  # m: ICP's CAD points shown (~10k: the array is resent on each change)
CLOUD_STRIDE = 3  # px: the cloud from every this-th pixel
LOOK_RANGE = 1.0  # m: a look's depth shown only this near the camera


def _m(ns, i, kind, rgba, size, pos=(0, 0, 0), points=(), text="", rot=None) -> Marker:
    m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD, text=text)
    m.header.frame_id = FRAME
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pos)
    m.pose.orientation.w = 1.0
    if rot is not None:  # 3x3 -> quaternion (x, y, z, w)
        from team_solution.geometry import matrix_to_rotvec

        v = matrix_to_rotvec(rot)
        a = float(np.linalg.norm(v))
        q = np.r_[np.sin(a / 2) * v / a, np.cos(a / 2)] if a > 1e-9 else np.r_[0, 0, 0, 1.0]
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (
            float(x) for x in q
        )
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
    m.color = ColorRGBA(**dict(zip("rgba", (float(c) for c in rgba), strict=True)))
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    return m


def _image(node, rgb: np.ndarray) -> Image:
    c = np.ascontiguousarray(rgb[::2, ::2, :3], np.uint8)
    msg = Image(height=c.shape[0], width=c.shape[1], encoding="rgb8", is_bigendian=0,
                step=c.shape[1] * 3, data=c.tobytes())  # fmt: skip
    msg.header.stamp, msg.header.frame_id = node.get_clock().now().to_msg(), "d455"
    return msg


class RvizShow(kw.Show):
    """``team_solution.knob_workflow.Show`` for RViz."""

    def __init__(self, node, cell: DoorCell, side: float = kw.ARUCO["side"]) -> None:
        self.node, self.side = node, side
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = node.create_publisher(MarkerArray, "/workflow/markers", latched)
        self.labels_pub = node.create_publisher(MarkerArray, "/workflow/labels", latched)
        self.pc = node.create_publisher(PointCloud2, "/workflow/cloud", latched)
        self.cam = node.create_publisher(Image, "/workflow/camera", latched)
        self.lock = threading.Lock()
        self.all: dict = {}
        self.labels: dict = {}  # the text markers: their own topic, to switch off in RViz
        self.clouds: dict = {}  # name -> [(points, rgb)]: ICP's, the last look's
        self.n_step = 0
        self.cell = cell
        self.n_look, self.n_path = 0, 0

    def _put(self, *markers: Marker) -> None:
        with self.lock:
            texts = sum(m.type == Marker.TEXT_VIEW_FACING for m in markers)
            for m in markers:
                text = m.type == Marker.TEXT_VIEW_FACING
                (self.labels if text else self.all)[(m.ns, m.id)] = m
            if texts < len(markers):
                self.pub.publish(MarkerArray(markers=list(self.all.values())))
            if texts:
                self.labels_pub.publish(MarkerArray(markers=list(self.labels.values())))

    def step(self, text: str) -> None:
        self.n_step += 1
        log.info("STEP %d: %s", self.n_step, text)

    def marker(self, frame, mk, where) -> None:
        import cv2

        img = np.ascontiguousarray(frame["color"][..., :3]).copy()
        label = f"{where}: marker " + ("found" if mk is not None else "NOT seen")
        if mk is not None:
            cv2.polylines(img, [mk.corners.round().astype(np.int32)], True, (40, 230, 60), 3)
            label += f", {mk.distance:.2f} m, {mk.view_deg:.0f} deg off square"
            h = self.side / 2
            sq = [mk.t[:3, 3] + h * (a * mk.t[:3, 0] + b * mk.t[:3, 1])
                  for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]  # fmt: skip
            c = mk.centre
            self._put(
                _m("marker", 0, Marker.LINE_STRIP, BLUE, (0.004, 0, 0), points=sq),
                _m("marker", 1, Marker.ARROW, BLUE, (0.006, 0.012, 0.02),
                   points=[c, c + 0.1 * mk.n]),
            )  # fmt: skip
        cv2.putText(img, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        self.cam.publish(_image(self.node, img))

    def cloud(self, frames, name: str) -> None:
        from team_solution import cabinet as cab

        got = [frame_cloud(f, CLOUD_STRIDE) for f in frames]
        if name == "look":  # beyond LOOK_RANGE: not the face (too near to read), what's behind
            cams = [(cab.frame_flange(f) @ cab.flange_cam(f))[:3, 3] for f in frames]
            near = [np.linalg.norm(p - c, axis=1) < LOOK_RANGE for (p, _), c in zip(got, cams)]
            got = [(p[k], rgb[k]) for (p, rgb), k in zip(got, near)]
        self.clouds[name] = got
        got = [g for c in self.clouds.values() for g in c]
        pts, rgb = np.vstack([g[0] for g in got]), np.vstack([g[1] for g in got])
        self.pc.publish(cloud_msg(self.node.get_clock().now().to_msg(), pts, rgb))

    def rough(self, cell: DoorCell, guess, r: float, how: str) -> None:
        n, _, up = knob.door_plane(cell)
        a = np.cross(up, n)
        ring = [guess + r * (np.cos(t) * a + np.sin(t) * up) for t in np.linspace(0, 2 * np.pi, 49)]
        self._put(
            _m("rough", 0, Marker.SPHERE, ROUGH, (0.06,) * 3, guess),
            _m("rough", 1, Marker.LINE_STRIP, MAGENTA, (0.003, 0, 0), points=ring),
            _m("rough", 2, Marker.TEXT_VIEW_FACING, MAGENTA, LABEL, guess + (r + 0.02) * up,
               text=f"rough knob ({how})"),
        )  # fmt: skip

    def icp(self, cell: DoorCell, cloud, rms, inliers, cad=None) -> None:
        from team_solution import cabinet

        if cad is not None:
            self._put(_m("icp_cad", 0, Marker.POINTS, PINK, (0.006, 0.006, 0),
                         points=cabinet.voxel_down(np.asarray(cad), CAD_VOXEL)))  # fmt: skip

        pts = cabinet.voxel_down(np.asarray(cloud), 0.012)
        disc = knob.nominal_disc(cell)
        n, _, up = knob.door_plane(cell)
        a = np.cross(up, n)
        edge = disc - knob.H_FACE * n
        face = [edge + 0.1 * (sa * a + sb * up)
                for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]  # fmt: skip
        self._put(
            _m("icp", 0, Marker.POINTS, GREY, (0.005, 0.005, 0), points=pts),
            _m("icp", 1, Marker.LINE_STRIP, MAGENTA, (0.004, 0, 0), points=face),
            _m("icp", 2, Marker.SPHERE, MAGENTA, (0.02,) * 3, disc),
            _m("icp", 3, Marker.ARROW, MAGENTA, (0.006, 0.012, 0.02),
               points=[disc, disc + 0.1 * n]),
        )  # fmt: skip

    def look(self, frame, cell, guess, got, why, label) -> None:
        img = knob.annotate(frame, cell, guess, got, why, label=label, roi=kw.SEARCH_R)
        self.cam.publish(_image(self.node, img))
        if got is not None:
            self.n_look += 1
            self._put(_m("looks", self.n_look, Marker.SPHERE, YELLOW, (0.015,) * 3, got.disc))

    def look_task(self, frame, guess, got, why) -> None:
        img = knob.annotate(frame, self.cell, guess, got, why, label="the task's look")
        self.cam.publish(_image(self.node, img))
        if got is not None:
            self.n_look += 1
            self._put(_m("looks", self.n_look, Marker.SPHERE, GREEN, (0.012,) * 3, got.disc))

    def knob(self, disc, n, along) -> None:
        r = knob.frame_of(along, n, disc)[:3, :3]
        d = knob.DISC_D
        self._put(
            _m("knob", 0, Marker.CYLINDER, GREEN, (d * 2, d * 2, 0.004), disc, rot=r),
            _m("knob", 1, Marker.ARROW, GREEN, (0.005, 0.01, 0.015),
               points=[disc - 0.05 * n, disc + 0.12 * n]),
            _m("knob", 2, Marker.LINE_LIST, GREEN, (0.006, 0, 0),
               points=[disc - knob.BAR_L / 2 * along, disc + knob.BAR_L / 2 * along]),
            _m("knob", 3, Marker.TEXT_VIEW_FACING, GREEN, LABEL, disc + [0, 0, 0.035],
               text="knob"),
        )  # fmt: skip

    def cabinet(self, cell: DoorCell) -> None:
        self.cell = cell
        axis = cell.door_rot @ cell.hinge_axis
        axis *= np.sign(axis[2]) or 1.0
        lo, hi = cell.hinge + 0.235 * axis, cell.hinge + 1.915 * axis
        disc_door = knob.AXIS_DOOR + knob.LOCK_ROT @ [0.0, 0.0, knob.H_FACE]
        arc = [cell.door_point(disc_door, a) for a in np.arange(0.0, knob.MAX_OPEN + 1, 2.0)]
        foot = cell.hinge + (arc[0] - cell.hinge) @ axis * axis
        spokes = [p for a in (0.0, 45.0, 90.0) for p in (foot, cell.door_point(disc_door, a))]
        self._put(
            _m("hinge", 0, Marker.LINE_LIST, MAGENTA, (0.008, 0, 0), points=[lo, hi]),
            _m("hinge", 1, Marker.TEXT_VIEW_FACING, MAGENTA, LABEL, hi + [0, 0, 0.03],
               text="hinge (CAD)"),
            _m("door", 0, Marker.LINE_STRIP, ORANGE, (0.010, 0, 0), points=arc),
            _m("door", 1, Marker.LINE_LIST, ORANGE, (0.002, 0, 0), points=spokes),
        )  # fmt: skip

    def hinge_fit(self, cell: DoorCell, deg: float, end_deg: float) -> None:
        axis = cell.door_rot @ cell.hinge_axis
        axis *= np.sign(axis[2]) or 1.0
        lo, hi = cell.hinge + 0.235 * axis, cell.hinge + 1.915 * axis
        moved = 1000 * np.linalg.norm(cell.hinge - self.cell.hinge)
        disc_door = knob.AXIS_DOOR + knob.LOCK_ROT @ [0.0, 0.0, knob.H_FACE]
        way = [cell.door_point(disc_door, a)
               for a in np.r_[np.arange(deg, end_deg, 2.0), end_deg]]  # fmt: skip
        now = way[0]
        foot = cell.hinge + (now - cell.hinge) @ axis * axis
        self._put(
            _m("hinge_fit", 0, Marker.LINE_LIST, GREEN, (0.01, 0, 0), points=[lo, hi]),
            _m("hinge_fit", 1, Marker.TEXT_VIEW_FACING, GREEN, LABEL, lo - [0, 0, 0.03],
               text=f"hinge (force, {moved:.0f} mm off)"),
            _m("plan", 0, Marker.LINE_STRIP, GREEN, (0.014, 0, 0), points=way),
            _m("plan", 1, Marker.LINE_LIST, GREEN, (0.003, 0, 0), points=[foot, now]),
            _m("plan", 2, Marker.SPHERE, GREEN, (0.025,) * 3, now),
        )  # fmt: skip

    def inner_face(self, p, n, tcp=None) -> None:
        p, n = np.asarray(p, float), np.asarray(n, float)
        up = np.array([0.0, 0.0, 1.0])
        a = np.cross(up, n)
        a /= np.linalg.norm(a)
        sq = [p + 0.15 * (sa * a + sb * up)
              for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]  # fmt: skip
        ms = [
            _m("inner", 0, Marker.LINE_STRIP, BLUE, (0.005, 0, 0), points=sq),
            _m("inner", 1, Marker.ARROW, BLUE, (0.008, 0.016, 0.025), points=[p, p + 0.15 * n]),
            _m("inner", 2, Marker.TEXT_VIEW_FACING, BLUE, LABEL, p + [0, 0, 0.17],
               text="door's inner face"),
        ]  # fmt: skip
        if tcp is not None:
            ms.append(_m("inner", 3, Marker.SPHERE, CYAN, (0.03,) * 3, tcp))
        self._put(*ms)

    def path(self, joints) -> None:
        pts = kw.tcp_path([list(q) for q in joints])
        with self.lock:
            old = self.all.get(("path", 0))
        if old is not None:
            self.n_path += 1
            old.ns, old.id = "past", self.n_path % PAST
            old.color = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.5)
            old.scale.x = 0.004
            self._put(old)
        self._put(_m("path", 0, Marker.LINE_STRIP, CYAN, (0.010, 0, 0), points=pts))


def main() -> None:
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    latch = "--latch" in args
    if latch:
        from team_solution import latch_workflow as flow

        args = [a for a in args if a != "--latch"]
    else:
        flow = kw
    opts = flow.parser().parse_args(args)
    rclpy.init()
    node = rclpy.create_node("knob_workflow")
    show = RvizShow(node, DoorCell.load(opts.cell), opts.marker_side)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hw = HardwareClient(opts.url, timeout=10)
    joints = node.create_publisher(JointState, "/joint_states", 10)
    tcp = node.create_publisher(Marker, "/workflow/tcp", 10)

    def tick() -> None:
        try:
            q = hw.joints()
        except HardwareError:
            return
        msg = JointState(name=list(JOINT_NAMES), position=[float(v) for v in q])
        msg.header.stamp = node.get_clock().now().to_msg()
        joints.publish(msg)
        t = fk_matrix(q)
        tcp.publish(_m("tcp", 0, Marker.SPHERE, RED, (TCP_BALL,) * 3,
                       t[:3, 3] + knob.TCP_Z * t[:3, 2]))  # fmt: skip

    node.create_timer(0.1, tick)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    code = 1
    try:
        code = flow.main(args, show=show)
        print("RViz stays up: Ctrl-C to close", flush=True)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
