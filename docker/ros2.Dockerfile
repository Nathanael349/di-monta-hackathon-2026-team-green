# syntax=docker/dockerfile:1
# Slim ROS 2 Jazzy image for planning with MoveIt and RViz. DEPENDENCIES ONLY:
# the repo is bind-mounted at /ws and `make ros-build` builds ros2_ws into this
# checkout, so one image serves every clone/worktree and code changes need no rebuild.
# Based on ros-base (no Gazebo, no desktop extras); no GPU needed (RViz falls back to
# Mesa software rendering).
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# MoveIt (move_group, OMPL, KDL IK, RViz plugin), the UR20 model and its MoveIt config,
# and the Python deps of team_solution (numpy, pyyaml, pillow) from apt, so they match
# the ROS Python (3.12, numpy 1.26); scipy for the door task's ICP (--perceive); OpenCV for
# the knob task's detector.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit-ros-move-group \
      ros-jazzy-moveit-planners-ompl \
      ros-jazzy-moveit-kinematics \
      ros-jazzy-moveit-ros-visualization \
      ros-jazzy-moveit-simple-controller-manager \
      ros-jazzy-moveit-configs-utils \
      ros-jazzy-ur-description \
      ros-jazzy-rviz2 \
      ros-jazzy-xacro \
      ros-jazzy-robot-state-publisher \
      ros-jazzy-control-msgs \
      python3-colcon-common-extensions \
      python3-yaml python3-pil python3-scipy python3-opencv python3-pytest \
      libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh && mkdir -p /tmp/home && chmod 1777 /tmp/home

WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
