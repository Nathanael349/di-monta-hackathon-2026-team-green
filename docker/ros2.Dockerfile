# syntax=docker/dockerfile:1
# Slim ROS 2 Humble image for planning with MoveIt and RViz. DEPENDENCIES ONLY:
# the repo is bind-mounted at /ws and `make ros-build` builds ros2_ws into this
# checkout, so one image serves every clone/worktree and code changes need no rebuild.
# Based on ros-base (no Gazebo, no desktop extras); no GPU needed (RViz falls back to
# Mesa software rendering).
# BASE: any Humble image. ros-base is the slim default; osrf/ros:humble-desktop (already
# on some of our PCs) saves the download: `make ros-setup ROS_BASE=osrf/ros:humble-desktop`.
ARG BASE=ros:humble-ros-base
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# MoveIt (move_group, OMPL, KDL IK, RViz plugin), the UR20 model and its MoveIt config,
# and the Python deps of team_solution (numpy, pyyaml, pillow) from apt, so they match
# the ROS Python (3.10, numpy 1.21); scipy for the door task's ICP (--perceive); OpenCV for
# the knob task's detector.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-moveit-ros-move-group \
      ros-humble-moveit-planners-ompl \
      ros-humble-moveit-kinematics \
      ros-humble-moveit-ros-visualization \
      ros-humble-moveit-simple-controller-manager \
      ros-humble-moveit-configs-utils \
      ros-humble-ur-description \
      ros-humble-rviz2 \
      ros-humble-xacro \
      ros-humble-robot-state-publisher \
      ros-humble-control-msgs \
      python3-colcon-common-extensions \
      python3-yaml python3-pil python3-scipy python3-opencv python3-pytest \
      libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh && mkdir -p /tmp/home && chmod 1777 /tmp/home

WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
