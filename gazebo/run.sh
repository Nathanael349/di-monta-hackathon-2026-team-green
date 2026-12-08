#!/usr/bin/env bash
# On your PC. Desk only: nothing here can reach the real robot.
#
#   gazebo/run.sh                     build the cell and open Gazebo with the UR20
#   gazebo/run.sh --dx 0.04 --yaw 3   with the machine moved and turned (see build.py --help)
#   gazebo/run.sh --jaws              with the removal fingers on the gripper
#   gazebo/run.sh shell               a second terminal into the running simulator, for ctl.py
#   gazebo/run.sh panel               sliders and buttons for arm, gripper, nut and door
set -e
cd "$(dirname "$0")/.."
export HOST_UID=$(id -u) HOST_GID=$(id -g) RENDER_GID=$(getent group render | cut -d: -f3)
if [ "$1" = "panel" ]; then
  exec docker exec team-green-cell bash -c 'source /opt/ros/jazzy/setup.bash; cd /ws; exec python3 gazebo/panel.py'
fi
if [ "$1" = "shell" ]; then
  exec docker exec -it team-green-cell bash -c 'source /opt/ros/jazzy/setup.bash; cd /ws; exec bash'
fi
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python gazebo/build.py "$@"
xhost +SI:localuser:"$(id -un)" >/dev/null 2>&1 || true
exec docker compose run --rm --name team-green-cell ros bash gazebo/launch.sh
