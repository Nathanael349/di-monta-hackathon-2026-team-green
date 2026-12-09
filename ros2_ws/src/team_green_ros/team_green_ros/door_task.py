"""
door_task: ``team_solution.door`` with its free moves planned by MoveIt (``MoveItPlanner``).
Same arguments as ``python -m team_solution.door``; needs move_group running.

    make ros-mujoco                                   # MoveIt + RViz on the MuJoCo cell
    make door-moveit URL=http://localhost:8081        # this, in a second terminal

It reaches the robot only through the hardware server (``HardwareClient``), like hw_bridge.
"""

from __future__ import annotations

import sys
import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from team_green_ros.moveit_planner import MoveItPlanner, PlanError
from team_solution import door


def main() -> None:
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    rclpy.init()
    node = Node("door_task")
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        code = door.main(args, planner=MoveItPlanner(node, door.CELL_FILE))
    except PlanError as err:
        node.get_logger().error(f"stopped: {err}")
        code = 1
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
