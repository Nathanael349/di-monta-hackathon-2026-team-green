"""
MoveIt + RViz for the UR20, executed through hw_bridge.

    ros2 launch team_green_ros plan.launch.py                      # SimHardware (default)
    ros2 launch team_green_ros plan.launch.py sim:=false url:=http://localhost:8080
    ... time_scale:=2.0 rviz:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder

PKG = "team_green_ros"


def _nodes(context):
    ur_xacro = FindPackageShare("ur_description").perform(context) + "/urdf/ur.urdf.xacro"
    rviz_cfg = FindPackageShare(PKG).perform(context) + "/config/plan.rviz"
    moveit = (
        MoveItConfigsBuilder("ur", package_name=PKG)
        .robot_description(file_path=ur_xacro, mappings={"ur_type": "ur20", "name": "ur"})
        .robot_description_semantic(file_path="config/ur20.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
        .to_moveit_configs()
    )
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[moveit.robot_description],
        ),
        Node(
            package=PKG,
            executable="hw_bridge",
            output="screen",
            parameters=[
                {
                    "sim": arg("sim") == "true",
                    "url": arg("url"),
                    "time_scale": float(arg("time_scale")),
                }
            ],
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            output="screen",
            parameters=[moveit.to_dict(), {"publish_robot_description_semantic": True}],
        ),
    ]
    if arg("rviz") == "true":
        nodes.append(
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_cfg],
                parameters=[
                    moveit.robot_description,
                    moveit.robot_description_semantic,
                    moveit.robot_description_kinematics,
                    moveit.planning_pipelines,
                    moveit.joint_limits,
                ],
            )
        )
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("sim", default_value="true", description="SimHardware"),
            DeclareLaunchArgument("url", default_value="http://localhost:8080"),
            DeclareLaunchArgument("time_scale", default_value="1.0", description=">= 1: slower"),
            DeclareLaunchArgument("rviz", default_value="true"),
            OpaqueFunction(function=_nodes),
        ]
    )
