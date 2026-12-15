"""
hw_bridge: the only ROS node that reaches the robot, and only through the hardware server.

* ``/joint_states``: the robot's joints (``hw.joints()``), for MoveIt and RViz.
* ``/joint_trajectory_controller/follow_joint_trajectory``: MoveIt's "Execute" lands here and
  goes to ``hw.run_trajectory(times, positions)``. The server (or SimHardware) checks it and
  refuses what is unsafe before anything moves. Cancel -> ``hw.stop()``.

Parameters: ``sim`` (SimHardware instead of the server), ``url``, ``time_scale`` (>= 1,
stretches every trajectory), ``rate`` (Hz of /joint_states).
"""

from __future__ import annotations

import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

from team_solution.hw_client import HardwareClient, HardwareError
from team_solution.joint_trajectory import (
    JOINT_NAMES,
    held_end,
    reorder,
    sample,
    to_hw_trajectory,
)

Result = FollowJointTrajectory.Result


class HwBridge(Node):
    def __init__(self) -> None:
        super().__init__("hw_bridge")
        self.sim = self.declare_parameter("sim", True).value
        url = self.declare_parameter("url", "http://localhost:8080").value
        self.time_scale = float(self.declare_parameter("time_scale", 1.0).value)
        rate = float(self.declare_parameter("rate", 20.0).value)

        if self.sim:
            from team_solution.sim_hw import SimHardware

            self.hw = SimHardware()
            self.get_logger().info("SimHardware: no server, no robot")
        else:
            self.hw = HardwareClient(url)
            try:
                backend = self.hw.state().get("backend", "")
            except (HardwareError, OSError):
                backend = ""  # not up yet: assume the robot
            if backend == "mujoco":
                self.get_logger().info(f"MuJoCo cell at {url}: no robot")
            else:
                self.get_logger().warn(f"HARDWARE SERVER {url}: Execute moves the real robot")
        self.get_logger().info(f"time_scale = {self.time_scale}")

        self._lock = threading.Lock()
        self._busy = False
        self._anim = None  # sim only: (times, positions, t_start) being "executed"
        self._last_error = 0.0

        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.create_timer(
            1.0 / rate, self._publish_joints, callback_group=MutuallyExclusiveCallbackGroup()
        )
        self.action = ActionServer(
            self,
            FollowJointTrajectory,
            "joint_trajectory_controller/follow_joint_trajectory",
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=ReentrantCallbackGroup(),
        )

    # ------------------------------------------------------------- joint states

    def _publish_joints(self) -> None:
        with self._lock:
            anim = self._anim
        try:
            if anim:
                times, positions, t_start = anim
                q = sample(times, positions, time.monotonic() - t_start)
            else:
                q = self.hw.joints()
        except (HardwareError, OSError) as err:
            if time.monotonic() - self._last_error > 5.0:
                self.get_logger().error(f"cannot read the joints: {err}")
                self._last_error = time.monotonic()
            return
        msg = JointState(name=JOINT_NAMES, position=q)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)

    # ------------------------------------------------------------- trajectories

    def _on_goal(self, _goal) -> GoalResponse:
        with self._lock:
            if self._busy:
                self.get_logger().warn("refused: a trajectory is still running")
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def _on_cancel(self, _goal) -> CancelResponse:
        self.get_logger().warn("cancel: stopping the robot")
        self.hw.stop()
        return CancelResponse.ACCEPT

    def _execute(self, goal_handle):
        try:
            return self._run(goal_handle)
        finally:
            with self._lock:
                self._busy, self._anim = False, None

    def _run(self, goal_handle):
        traj = goal_handle.request.trajectory
        try:
            positions = reorder(traj.joint_names, [p.positions for p in traj.points])
            times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in traj.points]
            times, positions = held_end(*to_hw_trajectory(times, positions, self.time_scale))
        except ValueError as err:
            return self._abort(goal_handle, f"invalid trajectory: {err}")
        self.get_logger().info(f"executing {len(times)} points, {times[-1]:.1f} s")

        try:
            # Sim: checks it and arrives at once; we play it back on /joint_states below.
            # Server: blocks until the robot has arrived, stopped or failed.
            result = self.hw.run_trajectory(times, positions)
        except (HardwareError, OSError) as err:
            return self._abort(goal_handle, f"refused: {err}")

        if self.sim:
            t_start = time.monotonic()
            with self._lock:
                self._anim = (times, positions, t_start)
            while (elapsed := time.monotonic() - t_start) < times[-1]:
                if goal_handle.is_cancel_requested:
                    self.hw.q = sample(times, positions, elapsed)  # sim stops where it is
                    goal_handle.canceled()
                    return Result(error_code=Result.SUCCESSFUL, error_string="canceled")
                time.sleep(0.02)
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
            return Result(error_code=Result.SUCCESSFUL, error_string="canceled")
        elif result.get("status") != "arrived":
            return self._abort(goal_handle, f"{result.get('status')}: {result.get('message')}")

        goal_handle.succeed()
        return Result(error_code=Result.SUCCESSFUL)

    def _abort(self, goal_handle, message: str):
        self.get_logger().error(message)
        goal_handle.abort()
        return Result(error_code=Result.INVALID_GOAL, error_string=message)


def main() -> None:
    rclpy.init()
    node = HwBridge()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        if not node.sim:
            node.hw.stop()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
