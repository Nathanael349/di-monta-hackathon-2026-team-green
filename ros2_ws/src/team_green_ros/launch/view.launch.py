"""
RViz with the UR20's model and nothing that moves it: no MoveIt, no hw_bridge. The joints come
from whoever publishes ``/joint_states`` (``d455_view``). For looking only.

    ros2 launch team_green_ros view.launch.py            (make d455-view starts it)
"""

from launch import LaunchDescription
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

PKG = "team_green_ros"


def generate_launch_description():
    xacro = PathJoinSubstitution([FindPackageShare("ur_description"), "urdf", "ur.urdf.xacro"])
    description = ParameterValue(
        Command(["xacro ", xacro, " ur_type:=ur20 name:=ur"]), value_type=str
    )
    rviz = PathJoinSubstitution([FindPackageShare(PKG), "config", "view.rviz"])
    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": description}],
            ),
            Node(package="rviz2", executable="rviz2", arguments=["-d", rviz]),
        ]
    )
