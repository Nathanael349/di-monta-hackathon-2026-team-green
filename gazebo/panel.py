#!/usr/bin/env python3
"""
A small teach pendant for the Gazebo cell: joint sliders, tool jog, gripper, nut, door.

    gazebo/run.sh panel          (on your PC, while gazebo/run.sh is running)

It publishes to the simulator only (ROS discovery is limited to this PC). Never the real robot.
It checks no collisions: like in the real cell, you can drive the arm into the door.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from PyQt5 import QtCore, QtWidgets
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from team_solution.geometry import fk_matrix, ik, matrix_to_posture  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
HOME = [0, -90, 90, -90, -90, 0]
SPEED = 0.5  # rad/s, how fast the simulated arm follows


def gz(topic: str, kind: str, data: str) -> None:
    subprocess.Popen(["gz", "topic", "-t", topic, "-m", f"gz.msgs.{kind}", "-p", data])


class Panel(QtWidgets.QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.q = None  # the arm as it is now (rad)
        self.setWindowTitle("Cell control (simulator only)")
        self.pub = node.create_publisher(
            JointTrajectory, "/scaled_joint_trajectory_controller/joint_trajectory", 10
        )
        node.create_subscription(JointState, "/joint_states", self.joints_in, 10)
        layout = QtWidgets.QVBoxLayout(self)

        layout.addWidget(QtWidgets.QLabel("<b>Joints (degrees)</b>"))
        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid)
        self.sliders, self.numbers = [], []
        for i, name in enumerate(JOINTS):
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(-360, 360)
            slider.setMinimumWidth(320)
            slider.sliderMoved.connect(lambda _=0: self.from_sliders())
            slider.sliderReleased.connect(self.from_sliders)
            number = QtWidgets.QLabel("0")
            number.setMinimumWidth(44)
            grid.addWidget(QtWidgets.QLabel(name), i, 0)
            minus = self.button("-1", lambda _=0, i=i: self.nudge(i, -1))
            plus = self.button("+1", lambda _=0, i=i: self.nudge(i, 1))
            for col, widget in enumerate((minus, slider, plus, number), 1):
                grid.addWidget(widget, i, col)
            self.sliders.append(slider)
            self.numbers.append(number)

        layout.addWidget(QtWidgets.QLabel("<b>Tool jog</b> (robot base directions)"))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("step mm"))
        self.step = QtWidgets.QSpinBox()
        self.step.setRange(1, 100)
        self.step.setValue(20)
        row.addWidget(self.step)
        for axis, name in enumerate("XYZ"):
            for sign, mark in ((-1, "-"), (1, "+")):
                row.addWidget(self.button(name + mark, lambda _=0, a=axis, s=sign: self.jog(a, s)))
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("turn about tool axis"))
        row.addWidget(self.button("-5 deg", lambda: self.nudge(5, -5)))
        row.addWidget(self.button("+5 deg", lambda: self.nudge(5, 5)))
        row.addWidget(self.button("Home", lambda: self.send(np.radians(HOME))))
        layout.addLayout(row)

        layout.addWidget(QtWidgets.QLabel("<b>Gripper</b> (mm)"))
        self.grip = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.grip.setRange(33, 71)
        self.grip.setValue(71)
        self.grip.valueChanged.connect(self.gripper)
        layout.addWidget(self.grip)

        layout.addWidget(QtWidgets.QLabel("<b>Cell</b>"))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.button("Nut OFF", lambda: gz("/nut/detach", "Empty", "unused: true")))
        row.addWidget(self.button("Nut ON", lambda: gz("/nut/attach", "Empty", "unused: true")))
        for text, torque in (("Push door open", 20), ("Push door shut", -25), ("Let door go", 0)):
            row.addWidget(self.button(text, lambda _=0, t=torque: self.door(t)))
        layout.addLayout(row)

        self.say = QtWidgets.QLabel("waiting for the arm ...")
        layout.addWidget(self.say)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)

    def button(self, text, call):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(call)
        return b

    def tick(self) -> None:
        for _ in range(20):
            rclpy.spin_once(self.node, timeout_sec=0)

    def joints_in(self, msg: JointState) -> None:
        at = dict(zip(msg.name, msg.position, strict=False))
        if not all(f"{j}_joint" in at for j in JOINTS):
            return
        first = self.q is None
        self.q = np.array([at[f"{j}_joint"] for j in JOINTS])
        for slider, number, value in zip(self.sliders, self.numbers, self.q, strict=True):
            degrees = math.degrees(value)
            number.setText(f"{degrees:.0f}")
            if not slider.isSliderDown():
                slider.setValue(int(round(degrees)))
        if first:
            self.say.setText("ready")

    def send(self, goal) -> None:
        if self.q is None:
            return
        seconds = max(0.3, float(np.abs(np.asarray(goal) - self.q).max()) / SPEED)
        point = JointTrajectoryPoint(positions=[float(v) for v in goal])
        point.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))
        self.pub.publish(
            JointTrajectory(joint_names=[f"{j}_joint" for j in JOINTS], points=[point])
        )

    def from_sliders(self) -> None:
        if self.q is None:
            return
        goal = self.q.copy()
        for i, slider in enumerate(self.sliders):
            if slider.isSliderDown():
                goal[i] = math.radians(slider.sliderPosition())
        self.send(goal)

    def nudge(self, joint: int, degrees: float) -> None:
        if self.q is not None:
            goal = self.q.copy()
            goal[joint] += math.radians(degrees)
            self.send(goal)

    def jog(self, axis: int, sign: int) -> None:
        if self.q is None:
            return
        pose = fk_matrix(self.q)
        pose[axis, 3] += sign * self.step.value() / 1000
        goal = ik(matrix_to_posture(pose), self.q, [0.0] * 6, iterations=100)
        if goal is None or np.abs(np.array(goal) - self.q).max() > 0.6:
            self.say.setText("cannot jog there (out of reach or the arm would flip)")
            return
        x, y, z = pose[:3, 3]
        self.say.setText(f"flange to x {x:.3f}  y {y:.3f}  z {z:.3f} m")
        self.send(goal)

    def gripper(self, mm: int) -> None:
        for side in "lr":
            gz(f"/gripper/finger_{side}", "Double", f"data: {mm / 2000.0}")

    def door(self, torque: float) -> None:
        closing = float((ROOT / "gazebo/out/closing_torque.txt").read_text())
        gz("/model/door/joint/door_open/cmd_force", "Double", f"data: {torque - closing}")
        self.say.setText(f"door push {torque} Nm")


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("cell_panel")
    app = QtWidgets.QApplication(sys.argv)
    panel = Panel(node)
    panel.show()
    app.exec_()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
