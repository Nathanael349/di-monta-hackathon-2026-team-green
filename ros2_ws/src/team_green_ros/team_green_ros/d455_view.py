"""
d455_view: the wrist D455 live in RViz, while you move the arm (pendant, freedrive): its depth as
a coloured cloud in the robot's base frame, the arm (``/joint_states`` from the server), and the
knob's side face where the cabinet is thought to be, with how much of it the camera sees. For
finding a pose that sees the door's lock-side edge and the knob on it (the D455 sees nothing
nearer than ~0.4 m). Enter in its terminal saves frames there (``capture_poses``' format:
``team_solution.icp_check`` reads them).

    make d455-view URL=http://localhost:8080 D455_ARGS="--cabinet DX DY YAW UP"

It only reads from the hardware server (``rgbd``, ``joints``): it never moves the robot.

- ``/d455/cloud`` (PointCloud2, ``base``): the last frame's depth, coloured;
- ``/d455/markers``: the camera (arrow), the knob's side face where ``--cabinet`` puts it (a
  rectangle: blue, green once the depth covers it), the knob there (magenta), the knob seen in
  the depth (cyan), and a text: points on the face, the knob seen and how far from where the
  pose puts it, the camera's distance and slant to the face;
- ``/d455/color`` (Image): the colour image, half size;
- ``/joint_states``: the arm, for the robot model (``robot_state_publisher``).

Arguments: ``--url``, ``--hz`` (frames a second, 2), ``--cabinet DX DY YAW [UP]`` (where the
cabinet is: ``door.cabinet_offset``'s, m m deg m; default 11.12.'s, where the knob was gripped),
``--save-to`` (a folder; default ``data/captures/<time>-live``), ``--frames`` (saved per Enter, 3).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, JointState, PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from team_solution import cabinet, knob
from team_solution.door import DoorCell, cabinet_offset
from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.icp_check import FACE, FACE_DEPTH, axes, side_face
from team_solution.joint_trajectory import JOINT_NAMES

FRAME = "base"  # the controller's Base (our poses); the URDF's base_link is turned 180 deg
ACTUAL_1112 = [0.0571, 0.0336, -1.594, 0.0051]  # the cabinet where the knob was gripped, 11.12.
STRIDE = 3  # pixels: the cloud from every 3rd (240 x 427 at most)
MIN_Z, MAX_Z = 0.25, 2.5  # m along the camera's axis
FACE_SEEN = 300  # points on the face: it is well seen


def _rgba(r, g, b, a=1.0) -> ColorRGBA:
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def _marker(ns, i, kind, rgba, size, pos=(0, 0, 0), points=(), text="") -> Marker:
    m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD, text=text)
    m.header.frame_id = FRAME
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pos)
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
    m.color = _rgba(*rgba)
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    return m


def frame_cloud(frame: dict, stride: int = STRIDE) -> tuple[np.ndarray, np.ndarray]:
    """The frame's depth as base-frame points (m) and their colours (uint8 rgb)."""
    k = frame["intrinsics"]
    z = frame["depth"][::stride, ::stride].astype(float) * frame["depth_scale"]
    v, u = np.nonzero((z > MIN_Z) & (z < MAX_Z))
    zz = z[v, u]
    rgb = frame["color"][::stride, ::stride][v, u]
    u, v = u * stride, v * stride
    cam = np.column_stack([(u - k["cx"]) * zz / k["fx"], (v - k["cy"]) * zz / k["fy"], zz])
    t = cabinet.frame_flange(frame) @ cabinet.flange_cam(frame)
    return cam @ t[:3, :3].T + t[:3, 3], rgb


def cloud_msg(stamp, pts: np.ndarray, rgb: np.ndarray) -> PointCloud2:
    data = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    c = rgb.astype(np.uint32)
    data["rgb"] = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    msg = PointCloud2(height=1, width=len(pts), is_bigendian=False, point_step=16,
                      row_step=16 * len(pts), is_dense=True, data=data.tobytes())  # fmt: skip
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate("xyz")]  # fmt: skip
    msg.fields.append(PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1))
    msg.header.frame_id, msg.header.stamp = FRAME, stamp
    return msg


def save(frames: list[dict], folder: Path, name: str) -> Path:
    """``frames`` as ``capture_poses`` writes them: ``folder/name/name_<i>_{color,depth}.png``
    and ``_meta.json``."""
    import cv2

    out = folder / name
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(out / f"{name}_{i}_color.png"), cv2.cvtColor(f["color"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / f"{name}_{i}_depth.png"), f["depth"].astype(np.uint16))
        meta = {k: v for k, v in f.items() if k not in ("color", "depth")}
        meta["pose"] = name
        (out / f"{name}_{i}_meta.json").write_text(json.dumps(meta, default=_plain))
    return out


def _plain(v):
    return v.tolist() if isinstance(v, np.ndarray) else float(v)


class D455View:
    def __init__(self, node, hw: HardwareClient, cell: DoorCell, save_to: Path, frames: int):
        self.node, self.hw, self.cell = node, hw, cell
        self.save_to, self.n_save = save_to, frames
        self.cloud = node.create_publisher(PointCloud2, "/d455/cloud", 1)
        self.markers = node.create_publisher(
            MarkerArray, "/d455/markers",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))  # fmt: skip
        self.image = node.create_publisher(Image, "/d455/color", 1)
        self.joints = node.create_publisher(JointState, "/joint_states", 10)
        self.last: dict | None = None
        self.want_save, self.saved, self._buffer = 0, 0, []
        self.lock = threading.Lock()
        self.ax = axes(cell)
        self.disc = knob.nominal_disc(cell)
        self.edge = self.disc - knob.H_FACE * self.ax[0]

    def joints_tick(self) -> None:
        try:
            q = self.hw.joints()
        except HardwareError:
            return
        msg = JointState(name=list(JOINT_NAMES), position=[float(v) for v in q])
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.joints.publish(msg)

    def frame_tick(self) -> None:
        try:
            frame = self.hw.rgbd()
        except HardwareError as err:
            self.node.get_logger().warning(f"rgbd: {err}", throttle_duration_sec=5.0)
            return
        stamp = self.node.get_clock().now().to_msg()
        pts, rgb = frame_cloud(frame)
        self.cloud.publish(cloud_msg(stamp, pts, rgb))
        self._image(frame, stamp)
        self.markers.publish(MarkerArray(markers=self._markers(frame, pts)))
        with self.lock:
            if self.want_save:
                self._buffer.append(frame)
                if len(self._buffer) >= self.n_save:
                    self.saved += 1
                    out = save(self._buffer, self.save_to, f"live{self.saved}")
                    self.node.get_logger().info(f"saved {len(self._buffer)} frames: {out}")
                    self.want_save, self._buffer = 0, []

    def ask_save(self) -> None:
        with self.lock:
            self.want_save, self._buffer = 1, []

    def _image(self, frame: dict, stamp) -> None:
        c = np.ascontiguousarray(frame["color"][::2, ::2], np.uint8)
        msg = Image(height=c.shape[0], width=c.shape[1], encoding="rgb8", is_bigendian=0,
                    step=c.shape[1] * 3, data=c.tobytes())  # fmt: skip
        msg.header.stamp, msg.header.frame_id = stamp, "d455"
        self.image.publish(msg)

    def _markers(self, frame: dict, pts: np.ndarray) -> list[Marker]:
        got = side_face(pts, self.cell)
        t = cabinet.frame_flange(frame) @ cabinet.flange_cam(frame)
        cam, look = t[:3, 3], t[:3, 2]
        n, across, up = self.ax
        dist = float(np.linalg.norm(self.disc - cam))
        slant = float(np.degrees(np.arccos(np.clip(-look @ n, -1, 1))))  # 0: square to the face
        seen = got["face_points"] >= FACE_SEEN
        face_col = (0.1, 0.9, 0.2, 1.0) if seen else (0.2, 0.5, 1.0, 1.0)
        a, b = FACE
        corners = [self.edge + sa * a * across + sb * b * up
                   for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]  # fmt: skip
        out = [
            _marker("camera", 0, Marker.ARROW, (1, 1, 0.2, 1), (0.01, 0.02, 0.03),
                    points=[cam, cam + 0.2 * look]),
            _marker("face", 0, Marker.LINE_STRIP, face_col, (0.004, 0, 0), points=corners),
            _marker("face", 1, Marker.LINE_LIST, face_col, (0.002, 0, 0),
                    points=[c + d * FACE_DEPTH * n for c in corners[:4] for d in (-1, 1)]),
            _marker("knob", 0, Marker.SPHERE, (0.95, 0.2, 0.9, 0.9), (0.02, 0.02, 0.02),
                    self.disc),
        ]  # fmt: skip
        text = (
            f"side face: {got['face_points']} points {'(seen)' if seen else ''}\n"
            f"camera {dist:.2f} m from the knob, {slant:.0f} deg off square"
        )
        if "knob" in got:
            k, off = np.asarray(got["knob"]), got["knob_off_mm"]
            out.append(_marker("knob", 1, Marker.SPHERE, (0.1, 0.9, 0.95, 0.9),
                               (0.025, 0.025, 0.025), k))  # fmt: skip
            text += (f"\nknob in the depth: {got['knob_points']} pts, {off['across']:+.0f} mm "
                     f"across, {off['up']:+.0f} up, {off['out']:.0f} out of the edge")  # fmt: skip
        else:
            text += f"\nknob in the depth: not seen ({got['knob_points']} pts)"
        if dist < 0.4:
            text += "\nTOO NEAR: the D455 sees nothing under ~0.4 m"
        out.append(_marker("text", 0, Marker.TEXT_VIEW_FACING, (1, 1, 1, 1), (0, 0, 0.03),
                           self.disc + [0, 0, 0.2], text=text))  # fmt: skip
        return out


def main(argv: list[str] | None = None) -> None:
    args_in = rclpy.utilities.remove_ros_args(sys.argv if argv is None else argv)[1:]
    ap = argparse.ArgumentParser(prog="d455_view", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--cabinet", nargs="+", type=float, default=ACTUAL_1112,
                    metavar="DX DY YAW [UP]")  # fmt: skip
    ap.add_argument(
        "--save-to", type=Path, default=Path("data/captures") / time.strftime("%Y%m%d-%H%M%S-live")
    )
    ap.add_argument("--frames", type=int, default=3)
    args = ap.parse_args(args_in)
    cell = DoorCell.load()
    t = cabinet_offset(cell, *args.cabinet[:3])
    if len(args.cabinet) > 3:
        t[2, 3] += args.cabinet[3]
    rclpy.init()
    node = rclpy.create_node("d455_view")
    view = D455View(node, HardwareClient(args.url, timeout=10), cell.moved(t), args.save_to,
                    args.frames)  # fmt: skip
    node.create_timer(0.1, view.joints_tick)
    stop = threading.Event()

    def frames() -> None:
        while not stop.is_set():
            t0 = time.monotonic()
            view.frame_tick()
            stop.wait(max(0.0, 1.0 / args.hz - (time.monotonic() - t0)))

    def keys() -> None:
        print(f"Enter: save {args.frames} frames to {args.save_to}/live<N>/   Ctrl-C: quit",
              flush=True)  # fmt: skip
        for _ in sys.stdin:
            view.ask_save()

    threading.Thread(target=frames, daemon=True).start()
    threading.Thread(target=keys, daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        stop.set()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
