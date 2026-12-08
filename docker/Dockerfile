# ROS 2 Jazzy + MoveIt 2 + UR20 model, for planning at your desk. See docs/ros.md.
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        make \
        python3-venv \
        ros-jazzy-moveit \
        ros-jazzy-moveit-py \
        ros-jazzy-rviz2 \
        ros-jazzy-ur-description \
        ros-jazzy-ur-moveit-config \
        ros-jazzy-ur-robot-driver \
    && rm -rf /var/lib/apt/lists/*

# The repo's own .venv points at paths on your PC, so the container has its own.
# --system-site-packages keeps rclpy and ROS's numpy importable.
ENV VENV=/opt/venv
WORKDIR /ws
COPY pyproject.toml README.md ./
RUN mkdir team_solution && touch team_solution/__init__.py \
    && python3 -m venv --system-site-packages "$VENV" \
    && "$VENV/bin/pip" install -q "numpy<2" -e ".[dev,sim]"

ENV PATH=/opt/venv/bin:$PATH
# ROS ships pytest plugins that our tests don't need.
ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc

# UR20 in Gazebo (desk only). Kept last, so the layers above are not rebuilt.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros2controlcli \
        ros-jazzy-ur-simulation-gz \
    && rm -rf /var/lib/apt/lists/*
