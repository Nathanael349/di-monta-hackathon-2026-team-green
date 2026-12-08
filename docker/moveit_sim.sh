#!/bin/bash
# MoveIt + RViz on a pretend UR20. use_mock_hardware is fixed on purpose: this never
# talks to a robot (docs/ros.md). robot_ip is required by the launch file but unused.
ros2 launch ur_robot_driver ur_control.launch.py \
    ur_type:=ur20 robot_ip:=0.0.0.0 use_mock_hardware:=true launch_rviz:=false &
exec ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur20 launch_rviz:=true
