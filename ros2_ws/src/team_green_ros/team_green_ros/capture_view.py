"""
capture_view: recorded depth captures and ICP's fit to them, in RViz, light (no MoveIt): the arm
still at one capture's joints, each capture's depth in its colours, the cabinet's CAD where each
fit puts it. Everything as point clouds, published once (latched).

    ros2 run team_green_ros capture_view data/captures/20261214-101113-live \\
        --poses live1 live2 live3 --arm live1 --fit data/icp_live.json      (make capture-view)

- ``/joint_states``: the arm at ``--arm``'s joints (the robot model, ``view.launch.py``);
- ``/capture/cloud1`` .. ``cloud3``: the depth of ``--poses`` (their first frame), coloured;
- ``/fit/cloud1`` .. ``cloud3``: the CAD where each pose's fit puts it (yellow, orange, red),
  ``/fit/merged``: all merged (green) (``--fit``: ``team_solution.icp_check``'s file);
- ``/fit/markers``: each fit's knob (a sphere round it, the knob's area), its side face (the
  door's lock-side edge: a square, ``plane/<fit>``) and the face's normal (an arrow); the plane
  fitted to the depth on that face (cyan, RANSAC), its normal; the cameras (arrows);
- ``/fit/labels``: their names, off in RViz (*Labels*). The depth plane against ICP's is logged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

from team_green_ros.d455_view import cloud_msg, frame_cloud
from team_green_ros.plane_view import _marker
from team_solution import knob
from team_solution.door import DoorCell
from team_solution.joint_trajectory import JOINT_NAMES
from team_solution.side_plane import (
    normals,
    ransac_plane,
    thin,
    view_points,
)

FIT_RGB = [(255, 225, 25), (255, 140, 25), (230, 60, 60)]  # each pose's fit
MERGED_RGB = (25, 230, 50)
DEPTH_RGBA = (0.1, 0.9, 1.0, 0.45)  # the plane fitted to the depth
FACE_HALF = 0.10  # m: the side face drawn (and the depth taken) this far round the knob's axis
# the depth plane: pixels within FACE_R of ICP's knob axis, their normal within FACE_NORMAL_DEG of
# ICP's face's (side_plane's way; no band round ICP's face: 14.12.'s depth face is ~36 mm behind
# it, the D455 reading ~6 % long). 14.12.: within 1 deg of side_plane's, 3.7 of ICP's
FACE_R = 0.15  # m
FACE_NORMAL_DEG = 15.0
SHOWN_NORMALS = 400  # the face's per-pixel normals drawn (short cyan lines)
KNOB_AREA = 0.06  # m: the sphere round the knob (its bar is ~60 mm long)
NORMAL = 0.15  # m: the normals' arrows
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def load_frame(folder: Path, pose: str) -> dict:
    """``pose``'s first frame in a ``capture_poses`` folder: meta, depth, colour (RGB)."""
    import cv2

    metas = sorted((folder / pose).glob("*_meta.json"))
    if not metas:
        raise FileNotFoundError(f"no {pose}/*_meta.json in {folder}")
    meta = metas[0]
    depth = cv2.imread(str(meta).replace("_meta.json", "_depth.png"), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(meta).replace("_meta.json", "_color.png"), cv2.IMREAD_COLOR)
    if depth is None:
        raise FileNotFoundError(f"no depth for {meta}")
    if color is None:  # no colour: grey
        color = np.full((*depth.shape[:2], 3), 180, np.uint8)
    else:
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return dict(json.loads(meta.read_text()), depth=depth, color=color)


def flat(n: int, rgb) -> np.ndarray:
    return np.tile(np.asarray(rgb, np.uint8), (n, 1))


def plane(ns: str, rgb, centre, r, label: str, labels: list) -> list[Marker]:
    """A square of the face (``FACE_HALF`` round ``centre``; ``r``'s columns: across, up,
    out of it), its normal (an arrow out of it); its name to ``labels``."""
    rgba = (*(np.asarray(rgb, float) / 255 if max(rgb) > 1 else rgb[:3]), 0.35)
    solid = (*rgba[:3], 1.0)
    n = r[:, 2]
    labels.append(_marker(ns, 2, Marker.TEXT_VIEW_FACING, solid, (0, 0, 0.022),
                          centre + FACE_HALF * r[:, 1] + 0.03 * r[:, 1], text=label))  # fmt: skip
    return [
        _marker(ns, 0, Marker.CUBE, rgba, (2 * FACE_HALF, 2 * FACE_HALF, 0.001), centre, r),
        _marker(
            ns, 1, Marker.ARROW, solid, (0.006, 0.014, 0.02), points=[centre, centre + NORMAL * n]
        ),  # fmt: skip
    ]


def depth_plane(frames: list[dict], edge, r, labels: list, log) -> list[Marker]:
    """The plane the depth shows on the side face, as ``side_plane`` finds it: the pixels
    within ``FACE_R`` of ICP's knob axis on its face (``edge``, ``r``) with their own normal
    (``side_plane.normals``) within ``FACE_NORMAL_DEG`` of its, all ``frames``; RANSAC. Drawn
    cyan with its normal and a few of the pixels' normals; how far it is from ICP's logged."""
    n0, cos = r[:, 2], np.cos(np.radians(FACE_NORMAL_DEG))
    pts, nrms = [], []
    for frame in frames:
        p = view_points([frame])[0].astype(float)
        nrm = normals(p)
        with np.errstate(invalid="ignore"):
            on = np.isfinite(p).all(2) & (np.linalg.norm(p - edge, axis=2) < FACE_R)
            on &= np.abs(np.nansum(nrm * n0, 2)) > cos
        pts.append(p[on])
        nrms.append(nrm[on])
    pts, nrms = np.vstack(pts), np.vstack(nrms)
    if len(pts) < 50:
        log.warning(f"the depth plane: only {len(pts)} pixels on the face with its normal")
        return []
    n, c, inl, rms = ransac_plane(thin(pts, 20000))
    n = n if n @ n0 >= 0 else -n
    centre = c + ((edge - c) @ r[:, 0]) * r[:, 0] + ((edge - c) @ r[:, 1]) * r[:, 1]
    centre -= ((centre - c) @ n) * n  # on the depth plane, across from ICP's axis point
    up = r[:, 1] - (r[:, 1] @ n) * n
    up /= np.linalg.norm(up)
    rd = np.column_stack([np.cross(up, n), up, n])
    angle = np.degrees(np.arccos(np.clip(n @ n0, -1, 1)))
    out = 1000 * float((c - edge) @ n0)
    log.info(f"the depth's plane on the face: {len(pts)} pixels, rms {1000 * rms:.1f} mm; "
             f"against ICP's: {angle:.1f} deg, {out:+.1f} mm out of it")  # fmt: skip
    pick = np.linspace(0, len(pts) - 1, min(SHOWN_NORMALS, len(pts))).astype(int)
    lines = []
    for q, m in zip(pts[pick], nrms[pick], strict=True):
        m = m if m @ n0 >= 0 else -m
        lines += [q, q + 0.02 * m]
    shown = _marker("normals/depth", 0, Marker.LINE_LIST, DEPTH_RGBA[:3] + (0.9,), (0.0015, 0, 0),
                    points=lines)  # fmt: skip
    return [*plane("plane/depth", DEPTH_RGBA, centre, rd, "depth (RANSAC)", labels), shown]


def main(argv: list[str] | None = None) -> None:
    raw = rclpy.utilities.remove_ros_args(sys.argv if argv is None else argv)[1:]
    ap = argparse.ArgumentParser(prog="capture_view", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("folder", type=Path, help="a capture_poses folder (live1/, pose2/, ...)")
    ap.add_argument("--poses", nargs="+", default=["live1", "live2", "live3"])
    ap.add_argument("--arm", help="the arm at this pose's joints (default: the first of --poses)")
    ap.add_argument("--fit", type=Path, help="team_solution.icp_check's --out file")
    ap.add_argument("--stride", type=int, default=2, help="every n-th depth pixel (1: all)")
    args = ap.parse_args(raw)

    frames = {p: load_frame(args.folder, p) for p in args.poses[:3]}
    arm_pose = args.arm or args.poses[0]
    arm = frames.get(arm_pose) or load_frame(args.folder, arm_pose)

    rclpy.init()
    node = rclpy.create_node("capture_view")
    log = node.get_logger()
    stamp = node.get_clock().now().to_msg()
    pubs = []  # kept: latched publishers must live (a late RViz gets the last message)

    def latched(topic: str, msg_type, msg) -> None:
        pub = node.create_publisher(msg_type, topic, LATCHED)
        pub.publish(msg)
        pubs.append((pub, msg))

    for i, (pose, frame) in enumerate(frames.items(), 1):
        pts, rgb = frame_cloud(frame, args.stride)
        latched(f"/capture/cloud{i}", PointCloud2, cloud_msg(stamp, pts, rgb))
        log.info(f"/capture/cloud{i}: {pose}, {len(pts)} points")

    markers: list[Marker] = []
    labels: list[Marker] = []
    if args.fit is not None:
        show = json.loads(args.fit.read_text())
        cell = DoorCell.load()
        single, face = 0, None
        for f in show["fits"]:
            pts = np.asarray(f["points"], float)
            merged = "+" in f["name"]
            rgb = MERGED_RGB if merged else FIT_RGB[single % len(FIT_RGB)]
            topic = "/fit/merged" if merged else f"/fit/cloud{single + 1}"
            single += 0 if merged else 1
            latched(topic, PointCloud2, cloud_msg(stamp, pts, flat(len(pts), rgb)))
            log.info(f"{topic}: ICP {f['name']}, {len(pts)} points, rms {f['rms_mm']:.1f} mm")
            fitted = cell.moved(np.asarray(f["t"], float))
            n, _, up = knob.door_plane(fitted)
            edge = knob.nominal_disc(fitted) - knob.H_FACE * n  # the knob's axis on the face
            r = np.column_stack([np.cross(up, n), up, n])  # across, up, out of the face
            name = "merged" if merged else f["name"]
            markers += plane(f"plane/{name}", rgb, edge, r, f"ICP {name}", labels)
            k = np.asarray(f["knob"], float)
            rgba = (*(np.asarray(rgb) / 255), 1.0)
            markers.append(_marker(f"knob/{name}", 0, Marker.SPHERE, (*rgba[:3], 0.35),
                                   (KNOB_AREA,) * 3, k))  # fmt: skip
            markers.append(_marker(f"knob/{name}", 1, Marker.SPHERE, rgba, (0.012,) * 3, k))
            if merged:
                face = (edge, r)
        if face is not None:  # the plane the depth shows there
            markers += depth_plane(list(frames.values()), *face, labels, log)
        for pose, cam in show.get("cameras", {}).items():
            p, z = np.asarray(cam["pos"]), np.asarray(cam["z"])
            markers.append(_marker(f"camera/{pose}", 0, Marker.ARROW, (0.6, 0.85, 1.0, 1.0),
                                   (0.01, 0.02, 0.03), points=[p, p + 0.15 * z]))  # fmt: skip
            labels.append(_marker(f"camera/{pose}", 1, Marker.TEXT_VIEW_FACING,
                                  (0.6, 0.85, 1.0, 1.0), (0, 0, 0.03), p - [0, 0, 0.04],
                                  text=pose))  # fmt: skip
    latched("/fit/labels", MarkerArray, MarkerArray(markers=labels))
    latched("/fit/markers", MarkerArray, MarkerArray(markers=markers))

    joints = node.create_publisher(JointState, "/joint_states", 10)
    q = [float(v) for v in arm["joints"]]

    def tick() -> None:  # robot_state_publisher wants them repeated
        msg = JointState(name=list(JOINT_NAMES), position=q)
        msg.header.stamp = node.get_clock().now().to_msg()
        joints.publish(msg)

    node.create_timer(0.1, tick)
    log.info(f"the arm at {arm_pose}'s joints; RViz: config/capture.rviz")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
