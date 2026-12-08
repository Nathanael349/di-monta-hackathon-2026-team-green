#!/usr/bin/env bash
# Headless check of the world's physics, no robot. Run inside the container.
source /opt/ros/jazzy/setup.bash
cd /ws
gz sim -s -r gazebo/out/cell.sdf >/tmp/gz.log 2>&1 &
GZ=$!
sleep "${1:-12}"
echo "after start:  $(gazebo/ctl.py status)"
gazebo/ctl.py nut off >/dev/null
sleep 10
echo "nut off 10 s: $(gazebo/ctl.py status)"
gazebo/ctl.py door -25 >/dev/null
sleep 3
echo "door pushed shut 25 Nm: $(gazebo/ctl.py status)"
gazebo/ctl.py door 0 >/dev/null
grep -iE "err|warn" /tmp/gz.log | sort | uniq -c | head -8
kill $GZ; wait $GZ 2>/dev/null
