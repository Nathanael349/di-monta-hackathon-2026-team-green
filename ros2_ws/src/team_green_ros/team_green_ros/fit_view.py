"""
fit_view: how good ICP is, in RViz. Publishes ``team_solution.icp_check``'s file as markers on
``/fit/markers`` (latched, frame ``base``):

- ``cloud/<pose>``: the depth the camera measured at each pose (white, light blue, ...);
- ``fit/<name>``: the cabinet's CAD where that fit puts it (pose alone: yellow / orange; all
  merged: green), its knob a sphere, the error in text;
- ``actual``: the cabinet's CAD where it really is (magenta), its knob;
- ``error``: a line from each fit's knob to the real one, and a circle round the merged fit's
  knob, in the knob's plane, through the real one (how big a circle ICP needs);
- ``camera/<pose>``: where the camera was and where it looked.

    ros2 run team_green_ros fit_view data/icp_check.json            (make icp-view)

Toggle the namespaces in RViz's "ICP check" display to compare one at a time.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

FRAME = "base"  # the controller's Base (our poses); the URDF's base_link is turned 180 deg
CLOUD = [(0.95, 0.95, 0.95, 0.8), (0.55, 0.8, 1.0, 0.8), (1.0, 0.8, 0.55, 0.8)]
SINGLE = [(1.0, 0.9, 0.1, 0.5), (1.0, 0.55, 0.1, 0.5), (0.9, 0.4, 0.4, 0.5)]
MERGED, ACTUAL = (0.1, 0.9, 0.2, 0.6), (0.95, 0.2, 0.9, 0.6)


def _marker(ns: str, i: int, kind: int, rgba, size=(0.01, 0.01, 0.01), pos=(0, 0, 0),
            points=(), text: str = "") -> Marker:  # fmt: skip
    m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD, text=text)
    m.header.frame_id = FRAME
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pos)
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
    m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    return m


def markers(show: dict) -> list[Marker]:
    """The file's content as markers (see the module)."""
    out = []
    for i, (pose, pts) in enumerate(show["clouds"].items()):
        out.append(_marker(f"cloud/{pose}", 0, Marker.POINTS, CLOUD[i % len(CLOUD)],
                           (0.006, 0.006, 0), points=pts))  # fmt: skip
    real = np.asarray(show["actual"]["knob"]) if "actual" in show else None
    n_single = 0
    for j, f in enumerate(show["fits"]):
        merged = "+" in f["name"]
        rgba = MERGED if merged else SINGLE[n_single % len(SINGLE)]
        n_single += 0 if merged else 1
        ns, k = f"fit/{f['name']}", np.asarray(f["knob"])
        out.append(_marker(ns, 0, Marker.POINTS, rgba, (0.007, 0.007, 0), points=f["points"]))
        out.append(_marker(ns, 1, Marker.SPHERE, (*rgba[:3], 1.0), (0.02, 0.02, 0.02), k))
        label = f"ICP {f['name']}"
        if "error_mm" in f:
            e = f["error_mm"]
            label += (f"\n{e['total']:.0f} mm off: depth {e['depth']:+.0f}, across "
                      f"{e['across']:+.0f}, up {e['up']:+.0f}")  # fmt: skip
        out.append(_marker(ns, 2, Marker.TEXT_VIEW_FACING, (*rgba[:3], 1.0), (0, 0, 0.018),
                           k + [0, 0, 0.07 + 0.05 * j], text=label))  # fmt: skip
        if real is not None:
            out.append(_marker("error", len(out), Marker.LINE_LIST, (*rgba[:3], 1.0),
                               (0.003, 0, 0), points=[k, real]))  # fmt: skip
        if merged and real is not None:  # the circle round the merged knob through the real one
            ax = np.asarray(show["axes"])  # depth, across, up
            r = float(np.linalg.norm((real - k) @ ax[1:].T))
            ring = [k + r * (np.cos(a) * ax[1] + np.sin(a) * ax[2])
                    for a in np.linspace(0, 2 * np.pi, 73)]  # fmt: skip
            out.append(_marker("error", len(out), Marker.LINE_STRIP, (*rgba[:3], 1.0),
                               (0.003, 0, 0), points=ring))  # fmt: skip
            out.append(_marker("error", len(out), Marker.TEXT_VIEW_FACING, (*rgba[:3], 1.0),
                               (0, 0, 0.018), k + r * ax[2] + [0, 0, 0.03],
                               text=f"circle {1000 * r:.0f} mm (in the knob's plane)"))  # fmt: skip
    if real is not None:
        a = show["actual"]
        out.append(_marker("actual", 0, Marker.POINTS, ACTUAL, (0.007, 0.007, 0),
                           points=a["points"]))  # fmt: skip
        out.append(_marker("actual", 1, Marker.SPHERE, (*ACTUAL[:3], 1.0), (0.025, 0.025, 0.025),
                           real))  # fmt: skip
        out.append(_marker("actual", 2, Marker.TEXT_VIEW_FACING, (*ACTUAL[:3], 1.0),
                           (0, 0, 0.018), real - [0, 0, 0.06], text="actual knob"))  # fmt: skip
    for i, (pose, cam) in enumerate(show.get("cameras", {}).items()):
        p, z = np.asarray(cam["pos"]), np.asarray(cam["z"])
        rgba = CLOUD[i % len(CLOUD)]
        out.append(_marker(f"camera/{pose}", 0, Marker.ARROW, (*rgba[:3], 1.0),
                           (0.01, 0.02, 0.03), points=[p, p + 0.15 * z]))  # fmt: skip
        out.append(_marker(f"camera/{pose}", 1, Marker.TEXT_VIEW_FACING, (*rgba[:3], 1.0),
                           (0, 0, 0.03), p + [0, 0, 0.05], text=pose))  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    args = rclpy.utilities.remove_ros_args(sys.argv if argv is None else argv)[1:]
    if not args:
        sys.exit("usage: fit_view FILE (team_solution.icp_check's --out)")
    show = json.loads(open(args[0]).read())
    rclpy.init()
    node = rclpy.create_node("fit_view")
    pub = node.create_publisher(
        MarkerArray,
        "/fit/markers",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    msg = MarkerArray(markers=markers(show))
    pub.publish(msg)
    node.get_logger().info(f"/fit/markers: {len(msg.markers)} markers from {args[0]}")
    node.create_timer(5.0, lambda: pub.publish(msg))  # late RViz windows
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
