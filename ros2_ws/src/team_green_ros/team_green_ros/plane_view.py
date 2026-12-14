"""
plane_view: ``team_solution.side_plane``'s result in RViz, with the arm where it looked from.

    ros2 run team_green_ros plane_view <folder with side_plane.json> [--pose live1]
    (make side-plane-view PLANE_VIEW=<folder>)

Publishes (latched, frame ``base``: the controller's Base frame, the one the numbers are in):

- ``/plane/markers``:
  - ``plane``: the knob's side face (a thin green slab, 0.6 x 0.9 m round the knob);
  - ``knob``: the knob's bar (orange box, its size as seen in the depth), its axis (red arrow,
    0.15 m out of the face), its foot in each pose (small red spheres: the spread), a label;
  - ``marker``: the ArUco marker (magenta square on the face);
  - ``cloud/<pose>``: each pose's depth, thinned (white, light blue, light orange);
  - ``camera/<pose>``: where the camera was and where it looked (arrows);
  - ``search``: where the knob was looked for: the box round ICP's knob (cyan), or the circle
    round the marker;
  - ``candidates/<pose>``: every blob proud of the face there (green: passed the knob's size
    gate, red: rejected);
  - ``icp/cad``, ``icp/knob``: the cabinet's CAD where ICP put it (light blue points), its knob
    (magenta ball) and a yellow line from it to the knob detected (how far ICP was off);
- ``/joint_states`` (5 Hz): the arm at ``--pose`` (default the first), for the robot model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from team_solution.joint_trajectory import JOINT_NAMES

FRAME = "base"
CLOUD = [(0.95, 0.95, 0.95, 0.7), (0.55, 0.8, 1.0, 0.7), (1.0, 0.8, 0.55, 0.7)]
PLANE, KNOB, AXIS, MARK = (
    (0.2, 0.85, 0.3, 0.35),
    (1.0, 0.6, 0.1, 0.95),
    (0.9, 0.15, 0.15, 1.0),
    (0.9, 0.2, 0.9, 0.9),
)
PLANE_SIZE = (0.6, 0.9)  # m: sideways, up
ICP_CAD, ICP_KNOB, BOX = (0.6, 0.6, 0.95, 0.25), (0.95, 0.2, 0.95, 0.9), (0.2, 0.9, 1.0, 1.0)
CAND_OK, CAND_BAD = (0.2, 1.0, 0.2, 0.9), (1.0, 0.15, 0.15, 0.9)


def quat(r: np.ndarray) -> Quaternion:
    """A rotation matrix's quaternion."""
    m = np.asarray(r, float)
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))


def _marker(
    ns, i, kind, rgba, size=(0.01, 0.01, 0.01), pos=(0, 0, 0), rot=None, points=(), text=""
) -> Marker:
    m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD, text=text)
    m.header.frame_id = FRAME
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pos)
    m.pose.orientation = quat(np.eye(3) if rot is None else rot)
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
    m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    return m


def markers(result: dict, views: list[dict], clouds: dict, cad=None) -> list[Marker]:
    """``side_plane.json``'s result as markers (see the module)."""
    out = []
    n, up, side = (np.asarray(result[k]) for k in ("normal", "up", "side"))
    kb, mk = result.get("knob"), result.get("marker")
    centre = np.asarray(kb["foot"]) if kb else np.asarray(views[0]["c"])
    centre = centre - (centre @ n - result["d"]) * n
    face_rot = np.column_stack([side, up, n])  # box x: sideways, y: up, z: out of the face
    out.append(_marker("plane", 0, Marker.CUBE, PLANE, (*PLANE_SIZE, 0.002), centre, face_rot))
    out.append(
        _marker(
            "plane",
            1,
            Marker.TEXT_VIEW_FACING,
            (1, 1, 1, 1),
            (0, 0, 0.035),
            centre + up * (PLANE_SIZE[1] / 2 + 0.04),
            text=f"side_face\nn=({n[0]:.3f},{n[1]:.3f},{n[2]:.3f})\n"
            f"n.p={result['d']:.3f}m\nrms={result['rms'] * 1000:.1f}mm",
        )
    )
    if kb:
        foot, bar = np.asarray(kb["foot"]), np.asarray(kb["bar"])
        across = np.cross(n, bar)
        out.append(
            _marker(
                "knob",
                0,
                Marker.CUBE,
                KNOB,
                (kb["across"], kb["long"], max(kb["out"], 0.005)),
                foot + n * kb["out"] / 2,
                np.column_stack([across, bar, n]),
            )
        )
        out.append(
            _marker(
                "knob", 1, Marker.ARROW, AXIS, (0.008, 0.016, 0.02), points=[foot, foot + n * 0.15]
            )
        )
        for i, v in enumerate(views):
            if v.get("knob"):
                out.append(
                    _marker("knob", 10 + i, Marker.SPHERE, AXIS, (0.008,) * 3, v["knob"]["foot"])
                )
        out.append(
            _marker(
                "knob",
                2,
                Marker.TEXT_VIEW_FACING,
                (1, 0.8, 0.3, 1),
                (0, 0, 0.03),
                foot + n * 0.17,
                text="knob(rough)\n({},{},{})mm\n+-{:.0f}mm".format(
                    *np.round(foot * 1000).astype(int),
                    max(kb["spread_side"], kb["spread_up"]) * 500,
                ),
            )
        )
    if mk:
        c = np.asarray(mk["centre"])
        s = mk["side_depth"]
        out.append(_marker("marker", 0, Marker.CUBE, MARK, (s, s, 0.003), c + n * 0.002, face_rot))
    for i, (name, pts) in enumerate(clouds.items()):
        out.append(
            _marker(
                f"cloud/{name}",
                0,
                Marker.POINTS,
                CLOUD[i % len(CLOUD)],
                (0.005, 0.005, 0),
                points=pts,
            )
        )
    for i, v in enumerate(views):
        t = np.asarray(v["t_bc"])
        out.append(
            _marker(
                f"camera/{v['name']}",
                0,
                Marker.ARROW,
                CLOUD[i % len(CLOUD)][:3] + (1,),
                (0.01, 0.02, 0.03),
                points=[t[:3, 3], t[:3, 3] + t[:3, 2] * 0.25],
            )
        )
    return out + search_markers(result, views, cad)


def search_markers(result: dict, views: list[dict], cad=None) -> list[Marker]:
    """Where the knob was looked for and what was found there (see the module)."""
    out = []
    icp = result.get("icp")
    if cad is not None:
        out.append(_marker("icp/cad", 0, Marker.POINTS, ICP_CAD, (0.004, 0.004, 0), points=cad))
    if icp:
        f = np.asarray(icp["foot"])
        out.append(_marker("icp/knob", 0, Marker.SPHERE, ICP_KNOB, (0.025,) * 3, f))
        out.append(
            _marker(
                "icp/knob",
                1,
                Marker.TEXT_VIEW_FACING,
                ICP_KNOB[:3] + (1,),
                (0, 0, 0.03),
                f + np.asarray(icp["n"]) * 0.05 + np.asarray(icp["up"]) * 0.05,
                text="ICP_knob\n(CAD_fitted)",
            )
        )
        kb = result.get("knob")
        if kb:
            out.append(
                _marker(
                    "icp/knob",
                    2,
                    Marker.LINE_LIST,
                    (1, 1, 0.2, 1),
                    (0.004, 0, 0),
                    points=[f, np.asarray(kb["foot"])],
                )
            )
    for i, v in enumerate(views):
        s = v.get("search") or {}
        if s.get("by") == "icp" and i == 0:  # one box: the poses' are near the same
            c = np.asarray(s["centre"])
            a = np.asarray(s["side"]) * s["box"][0]
            b = np.asarray(s["up"]) * s["box"][1]
            corners = [c - a - b, c + a - b, c + a + b, c - a + b, c - a - b]
            out.append(_marker("search", 0, Marker.LINE_STRIP, BOX, (0.004, 0, 0), points=corners))
        elif s.get("by") == "aruco" and i == 0:
            c, r = np.asarray(s["centre"]), s["radius"]
            n, up, side = (np.asarray(result[k]) for k in ("normal", "up", "side"))
            ring = [
                c + r * (np.cos(a) * side + np.sin(a) * up) for a in np.linspace(0, 2 * np.pi, 49)
            ]
            out.append(_marker("search", 0, Marker.LINE_STRIP, BOX, (0.004, 0, 0), points=ring))
        for j, cand in enumerate(v.get("candidates", [])):
            rgba = CAND_OK if cand["ok"] else CAND_BAD
            out.append(
                _marker(
                    f"candidates/{v['name']}", j, Marker.SPHERE, rgba, (0.014,) * 3, cand["foot"]
                )
            )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="side_plane's result in RViz")
    ap.add_argument("folder", type=Path, help="where side_plane.json is")
    ap.add_argument("--pose", help="the arm shown at this pose (default the first)")
    args, ros_args = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    data = json.loads((args.folder / "side_plane.json").read_text())
    extra = json.loads((args.folder / "side_plane_clouds.json").read_text())
    joints = extra["joints"]
    pose = args.pose or next(iter(joints))
    rclpy.init(args=ros_args)
    node = rclpy.create_node("plane_view")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(MarkerArray, "/plane/markers", latched)
    js = node.create_publisher(JointState, "/joint_states", 10)
    pub.publish(
        MarkerArray(
            markers=markers(data["result"], data["views"], extra["clouds"], extra.get("cad"))
        )
    )
    q = [float(x) for x in joints[pose]]

    def tick():
        msg = JointState(name=list(JOINT_NAMES), position=q)
        msg.header.stamp = node.get_clock().now().to_msg()
        js.publish(msg)

    node.create_timer(0.2, tick)
    node.get_logger().info(f"/plane/markers from {args.folder}; the arm at {pose}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
