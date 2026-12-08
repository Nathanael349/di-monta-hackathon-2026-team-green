#!/usr/bin/env bash
# Inside the container: the cell, the UR20 with its ros2_control controllers, camera topics in ROS.
source /opt/ros/jazzy/setup.bash
cd /ws
ros2 run ros_gz_bridge parameter_bridge \
  '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image' \
  '/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image' \
  '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' >/tmp/bridge.log 2>&1 &
# the door's closer (only non-zero with --mount: a leaning cabinet closes the door by gravity)
( sleep 10; gz topic -t /model/door/joint/door_open/cmd_force -m gz.msgs.Double -p "data: -$(cat gazebo/out/closing_torque.txt)" ) >/dev/null 2>&1 &
exec ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur20 \
  description_file:=/ws/gazebo/out/robot.urdf.xacro world_file:=/ws/gazebo/out/cell.sdf \
  gazebo_gui:="${GUI:-true}" launch_rviz:=false
