#!/bin/bash
# Source ROS and, once built (`make ros-build`), this checkout's colcon workspace.
# team_solution is importable from the bind-mounted repo.
set -e
export XDG_RUNTIME_DIR="/tmp/runtime-$(id -u)"
mkdir -p -m 0700 "$XDG_RUNTIME_DIR"
source /opt/ros/humble/setup.bash
export PYTHONPATH="/ws${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f /ws/ros2_ws/install/setup.bash ]]; then
  source /ws/ros2_ws/install/setup.bash
fi
exec "$@"
