"""
knob_task: ``team_solution.knob`` (open the door by its T-handle with the 2FG7) with its free
moves (home, to the two looks, in front of the knob, home again) planned by MoveIt around the cell:
the 2FG7 and the D455 on tool0, the lock on the door. Same arguments as
``python -m team_solution.knob``; needs move_group running.

    make mujoco-knob-cell                             # the cell with the lock and the 2FG7
    make ros-mujoco                                   # MoveIt + RViz on it
    make knob-moveit URL=http://localhost:8081        # this, in a third terminal

It reaches the robot only through the hardware server (``HardwareClient``), like hw_bridge.
"""

from __future__ import annotations

import sys
import threading

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from team_green_ros.moveit_planner import MoveItPlanner, PlanError
from team_solution import knob
from team_solution.door import CELL_FILE
from team_solution.scene import CellScene


def planner(node) -> MoveItPlanner:
    """MoveIt with the knob task's cell: the door without the CAD's rocker, the T-handle on it,
    the 2FG7 on the flange."""
    scene = knob.without_rocker(CellScene.load(CELL_FILE))
    return MoveItPlanner(node, CELL_FILE, scene=scene, tool=knob.tool_shapes(scene),
                         extras=knob.lock_shapes)  # fmt: skip


def main() -> None:
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    rclpy.init()
    node = Node("knob_task")
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        code = knob.main(args, planner=planner(node))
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
