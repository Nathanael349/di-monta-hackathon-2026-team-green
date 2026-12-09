"""
knob_task: ``team_solution.knob`` (open the door by its T-handle with the 2FG7) with its free
moves (home, to the two looks, in front of the knob, home again) planned by MoveIt around the cell:
the 2FG7 and the D455 on tool0, the lock on the door. Same arguments as
``python -m team_solution.knob``, plus ``--live-hz`` (0: off); needs move_group running.

    make mujoco-knob-cell                             # the cell with the lock and the 2FG7
    make ros-mujoco                                   # MoveIt + RViz on it
    make knob-moveit URL=http://localhost:8081        # this, in a third terminal

What the camera sees goes to RViz (``plan.rviz`` shows all three):
- ``/knob/detection`` (Image, latched): each of the task's looks, the OpenCV detection drawn on
  it: the disc, its centre and the bar (green), the search box round where it was expected (grey),
  or why it found nothing (red). These are the detections the grip is planned from.
- ``/knob/camera`` (Image): the same detector on the wrist camera all the time (``--live-hz``).
- ``/knob/markers`` (MarkerArray, ``base``): the CAD's knob (grey), the looks' disc and bar
  (green), the live one (yellow).

It reaches the robot only through the hardware server (``HardwareClient``), like hw_bridge.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray

from team_green_ros.moveit_planner import FRAME, MoveItPlanner, PlanError, pose
from team_solution import knob
from team_solution.door import CELL_FILE
from team_solution.hw_client import HardwareClient
from team_solution.scene import CellScene


def planner(node) -> MoveItPlanner:
    """MoveIt with the knob task's cell: the door without the CAD's rocker, the T-handle on it,
    the 2FG7 on the flange."""
    scene = knob.without_rocker(CellScene.load(CELL_FILE))
    return MoveItPlanner(node, CELL_FILE, scene=scene, tool=knob.tool_shapes(scene),
                         extras=knob.lock_shapes)  # fmt: skip


def image(node, rgb: np.ndarray) -> Image:
    data = np.ascontiguousarray(rgb, np.uint8).tobytes()
    msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", is_bigendian=0,
                step=rgb.shape[1] * 3, data=data)  # fmt: skip
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = "camera"
    return msg


def marker(node, ns: str, i: int, kind: int, pos, rot=None, size=(0.01, 0.01, 0.01),
           rgba=(1.0, 1.0, 1.0, 1.0), points=(), text: str = "") -> Marker:  # fmt: skip
    m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD, text=text)
    m.header.frame_id = FRAME
    m.header.stamp = node.get_clock().now().to_msg()
    m.pose = pose(pos, rot)
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
    m.color.r, m.color.g, m.color.b, m.color.a = (float(v) for v in rgba)
    for p in points:
        q = pose(p).position
        m.points.append(q)
    return m


class KnobView:
    """Publishes what the knob detector saw, for RViz."""

    GREEN, YELLOW, GREY = (0.15, 0.9, 0.25, 1.0), (1.0, 0.85, 0.1, 0.9), (0.6, 0.6, 0.6, 0.6)

    def __init__(self, node: Node, cell, cabinet=None):
        self.node = node
        self.cell = cell if cabinet is None else cell.moved(np.asarray(cabinet, float))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.looks = node.create_publisher(Image, "/knob/detection", latched)
        self.live = node.create_publisher(Image, "/knob/camera", 1)
        self.markers = node.create_publisher(
            MarkerArray, "/knob/markers",
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))  # fmt: skip
        self.guess = knob.nominal_disc(self.cell)  # the live view searches round the last look
        self.n = 0
        self._cad()

    def _cad(self) -> None:
        n, _, _ = knob.door_plane(self.cell)
        r = knob.frame_of(np.cross([0, 0, 1], n), n, self.guess)[:3, :3]
        d = knob.DISC_D
        self.markers.publish(MarkerArray(markers=[
            marker(self.node, "cad", 0, Marker.CYLINDER, self.guess, r, (d, d, 0.002), self.GREY),
            marker(self.node, "cad", 1, Marker.TEXT_VIEW_FACING, self.guess + [0, 0, 0.05],
                   size=(0, 0, 0.02), rgba=self.GREY, text="CAD's knob"),
        ]))  # fmt: skip

    def _found(self, ns: str, got: knob.Look, rgba, text: str) -> None:
        n, _, _ = knob.door_plane(self.cell)
        r = knob.frame_of(got.along, n, got.disc)[:3, :3]
        d, half = knob.DISC_D, knob.BAR_L / 2 * got.along
        self.markers.publish(MarkerArray(markers=[
            marker(self.node, ns, 0, Marker.CYLINDER, got.disc, r, (d, d, 0.003), rgba),
            marker(self.node, ns, 1, Marker.ARROW, [0, 0, 0], size=(0.004, 0.008, 0.01),
                   rgba=rgba, points=(got.disc - half, got.disc + half)),
            marker(self.node, ns, 2, Marker.TEXT_VIEW_FACING, got.disc + [0, 0, 0.08],
                   size=(0, 0, 0.02), rgba=rgba, text=text),
        ]))  # fmt: skip

    def seen(self, frame: dict, guess, got, why: str) -> None:
        """``open_by_knob``'s hook: one of the task's looks."""
        self.n += 1
        label = f"look {self.n}" + ("" if got is not None else ": FAILED")
        self.looks.publish(image(self.node, knob.annotate(frame, self.cell, guess, got, why,
                                                          label=label)))  # fmt: skip
        if got is not None:
            self.guess = got.disc
            off = 1000 * float(np.linalg.norm(got.disc - knob.nominal_disc(self.cell)))
            self._found("look", got, self.GREEN, f"look {self.n}: {off:.1f} mm from the CAD")

    def run_live(self, url: str, hz: float, stop: threading.Event) -> None:
        """The detector on the wrist camera, ``hz`` times a second, until ``stop``."""
        hw = HardwareClient(url)
        log = self.node.get_logger()
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                frame = hw.rgbd()
                got, why = knob.detect(frame, self.cell, self.guess)
                img = knob.annotate(frame, self.cell, self.guess, got, why, label="live")
                self.live.publish(image(self.node, img[::2, ::2]))  # half size: lighter
                if got is not None:
                    self._found("live", got, self.YELLOW, "live")
            except Exception as err:  # noqa: BLE001 - a view only: never stops the task
                log.warning(f"live knob view: {err}", throttle_duration_sec=10.0)
            stop.wait(max(0.0, 1.0 / hz - (time.monotonic() - t0)))


def main() -> None:
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    ap = knob.parser()
    ap.add_argument("--live-hz", type=float, default=2.0,
                    help="run the detector on the camera this often for RViz (0: off)")  # fmt: skip
    opts = ap.parse_args(args)
    rest = [a for i, a in enumerate(args)
            if a != "--live-hz" and (i == 0 or args[i - 1] != "--live-hz")]  # fmt: skip
    rclpy.init()
    node = Node("knob_task")
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    view = KnobView(node, *knob.load_cell(opts))
    stop = threading.Event()
    if opts.live_hz > 0:
        threading.Thread(target=view.run_live, args=(opts.url, opts.live_hz, stop),
                         daemon=True).start()  # fmt: skip
    try:
        code = knob.main(rest, planner=planner(node), seen=view.seen)
    except PlanError as err:
        node.get_logger().error(f"stopped: {err}")
        code = 1
    finally:
        stop.set()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
