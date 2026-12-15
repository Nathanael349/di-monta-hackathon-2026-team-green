VENV ?= .venv
BIN  := $(VENV)/bin
URL  ?= http://localhost:8080

.PHONY: help install check lint format test run dry-run gui sim sim-dry-run update-hw hooks clean
.PHONY: ros-setup ros-image ros-build ros-shell ros-up ros-down ros-test ros-sim ros-run ros-clean
.PHONY: install-sim mujoco-model mujoco mujoco-headless mujoco-door ros-mujoco door door-cell door-plan
.PHONY: door-moveit locate install-viz sweep collect collect-moving capture
.PHONY: mujoco-knob mujoco-knob-cell knob knob-drift knob-moveit knob-plan knob-sweep
.PHONY: icp-check icp-view capture-view d455-view knob-workflow latch-sim latch-sim-rviz side-plane side-plane-view

# make door: DOOR_ARGS="--confirm --scale 0.1" (ask before each stage, 10 % speed)
DOOR_ARGS ?=
KNOB_ARGS ?=
DRIFT_FILE ?= data/knob_drift.json
ICP_ARGS ?= data/captures/20261211-124123 --poses pose2 pose3 --actual 0.0571 0.0336 -1.594 0.0051
ICP_VIEW ?= data/icp_check.json
D455_ARGS ?=
LOCATE_ARGS ?=
SWEEP_ARGS ?=
# own PC: SIM_ARGS="--replay data/cell_recordings --points data/points.yaml"
SIM_ARGS ?=
# The team template, from which the organisers hand out new versions of the hardware
# interface (hw_client.py, sim_hw.py). ORGANISERS: set before forking the template.
TEMPLATE_URL ?= git@git-ce.rwth-aachen.de:di_monta_hackathon_2026/teams/team.git
HW_FILES := team_solution/hw_client.py team_solution/sim_hw.py

help:
	@echo "make install    venv + this package + dev tools"
	@echo "make check      lint + tests  (run before every push)"
	@echo "make format     fix formatting and import order"
	@echo "make run        run the solution against the hardware server (URL=$(URL))"
	@echo "make dry-run    look and perceive only"
	@echo "make gui        open the hardware server's GUI in the browser (URL=$(URL))"
	@echo "make sim        run the solution on your PC, no robot (SIM_ARGS=...)"
	@echo "make sim-dry-run"
	@echo "make update-hw  get the organisers' newest hw_client.py + sim_hw.py"
	@echo "make hooks      run 'make lint' before every commit"
	@echo ""
	@echo "ROS 2 + MoveIt in Docker (docs/ros_docker.md):"
	@echo "make ros-sim    RViz + MoveIt on SimHardware: drag, Plan, Execute"
	@echo "make ros-run    the same against the hardware server (URL=$(URL)): YOUR SLOT ONLY"
	@echo "make ros-shell  shell in the container      make ros-build  colcon build"
	@echo "make ros-test   colcon test                 make ros-setup  rebuild the image"
	@echo ""
	@echo "The cell in MuJoCo, desk only (docs/mujoco.md):"
	@echo "make install-sim    add MuJoCo to the venv     make mujoco-model  UR20 for it (Docker, once)"
	@echo "make mujoco         window + hardware server on $(MUJOCO_URL)"
	@echo "make ros-mujoco     MoveIt + RViz driving it (second terminal)"
	@echo "make mujoco-door    watch the arm push the knob and open the door by suction"
	@echo "make door URL=$(MUJOCO_URL)   the same task as a client, as on the robot (DOOR_ARGS=...)"
	@echo "make door-moveit URL=...   the same, free moves planned by MoveIt (make ros-mujoco first)"
	@echo "make locate URL=...  find the cabinet from where the arm is (LOCATE_ARGS=\"--near --push\")"
	@echo "make collect URL=... record frames along po1 -> po2 (GUI points), no fit"
	@echo "make collect-moving URL=...  the same, one slow move, frames all the way"
	@echo "make sweep URL=...   the same, then the cabinet from all frames"
	@echo "make capture URL=... to pose1 and pose2 (slot 10.12.), RGB-D frames at each (CAPTURE_ARGS)"
	@echo "                    add --viz web to LOCATE_ARGS / DOOR_ARGS: a live 3D view on :9090"
	@echo "                    (make install-viz first)"
	@echo "make mujoco-knob    watch the 2FG7 see the knob's white disc, grip, turn it and pull the door"
	@echo "                    open (MUJOCO_ARGS=\"--knob 0.02 -0.015\": the knob moved, found by the camera)"
	@echo "make mujoco-knob-cell  that cell alone, a server on $(MUJOCO_URL), for:"
	@echo "make knob URL=...   the knob task as a client (KNOB_ARGS=\"--confirm --scale 0.1\")"
	@echo "make knob-drift     the knob task, then the force drift swept in free air (DRIFT_FILE)"
	@echo "make icp-check      ICP on recorded captures against the actual pose; make icp-view: in RViz"
	@echo "make d455-view URL=...  the wrist camera live in RViz as you move the arm; Enter saves frames"
	@echo "make side-plane URL=...  to the 14.12. live poses, RGB-D, the knob's side face + a rough knob"
	@echo "                    (SIDE_PLANE_ARGS=\"--replay <captures>\": no robot); make side-plane-view: in RViz"
	@echo "make knob-workflow URL=...  face (ICP, or --aruco) -> knob -> grip, turn, open, shown in RViz"
	@echo "make knob-moveit URL=...  the same, free moves planned by MoveIt (make ros-mujoco first)"
	@echo "make latch-sim      the knob workflow, the door onto the latch on the table, the TCP square to"
	@echo "                    the door's inner face from the latch's marker: all in MuJoCo (LATCH_ARGS)"
	@echo "make latch-sim-rviz the same, shown in RViz too (rough knob, knob, hinge from the force, way on)"
	@echo "make knob-plan      how close each move of the knob task comes to the cell and itself"
	@echo "make knob-sweep     the knob task told the cabinet a little off (ICP's error), ~30 min"
	@echo "make door-cell      measure the door and knob in the CAD -> team_solution/door_cell.json"
	@echo "make door-plan      how close each stage of the door task comes to the cell and itself"
	@echo "                    (DOOR_PLAN_ARGS=--range: over moved and leaning cabinets, ~5 min)"

$(BIN)/python:
	python3 -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip

install: $(BIN)/python
	$(BIN)/pip install -e ".[dev]"

install-viz: $(BIN)/python
	$(BIN)/pip install -e ".[dev,viz]"

check: lint test

lint:
	$(BIN)/ruff check . && $(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix . && $(BIN)/ruff format .

# PYTHONPATH cleared: a sourced host ROS would load its pytest plugins into the venv.
test:
	PYTHONPATH= $(BIN)/pytest

run:
	$(BIN)/python -m team_solution --url $(URL)

dry-run:
	$(BIN)/python -m team_solution --url $(URL) --dry-run

# the door task, against any hardware server: MuJoCo (URL=$(MUJOCO_URL)) or the robot (YOUR SLOT)
door:
	$(BIN)/python -m team_solution.door --url $(URL) $(DOOR_ARGS)

# Localisation test on the robot: find the cabinet from where you left the arm, then (with
# LOCATE_ARGS="--near --push") refit from close and push the knob. Every motion asks first.
locate:
	$(BIN)/python -m team_solution.locate --url $(URL) $(LOCATE_ARGS)

sweep:
	$(BIN)/python -m team_solution.sweep --url $(URL) $(SWEEP_ARGS)

capture:
	$(BIN)/python -m team_solution.capture_poses --url $(URL) $(CAPTURE_ARGS)

collect:
	$(BIN)/python -m team_solution.sweep --url $(URL) --no-fit $(SWEEP_ARGS)

collect-moving:
	$(BIN)/python -m team_solution.sweep --url $(URL) --no-fit --continuous $(SWEEP_ARGS)

gui:
	python3 -m webbrowser -t "$(URL)"

sim:
	$(BIN)/python -m team_solution --sim $(SIM_ARGS)

sim-dry-run:
	$(BIN)/python -m team_solution --sim --dry-run $(SIM_ARGS)

update-hw:
	git fetch --quiet $(TEMPLATE_URL) main
	git checkout FETCH_HEAD -- $(HW_FILES)
	@grep -h 'CLIENT_VERSION = ' team_solution/hw_client.py
	@echo "updated $(HW_FILES) — run 'make check', then commit: git commit -m 'chore: update hardware interface'"

hooks:
	git config core.hooksPath scripts/hooks

# ---------------------------------------------------------------- ROS 2 in Docker
# The image holds dependencies only; this checkout is mounted at /ws and colcon builds
# into ros2_ws/. Nothing runs on the host but docker compose. See docs/ros_docker.md.
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)
export COMPOSE_PROJECT_NAME ?= teamgreen-$(notdir $(CURDIR))
export ROS_DOMAIN_ID ?= 42
# the image's base: ROS_BASE=osrf/ros:humble-desktop reuses that image if it's already here
export ROS_BASE ?= ros:humble-ros-base
ROS_IMAGE  := team-green/ros2:humble
COMPOSE    ?= docker compose -f docker/docker-compose.yml
ROS_RUN    := $(COMPOSE) run --rm ros2
# >= 1 stretches every trajectory (10 % -> 50 % -> 100 %: TIME_SCALE=10, 2, 1)
TIME_SCALE ?= 1.0
ROS_LAUNCH := ros2 launch team_green_ros plan.launch.py time_scale:=$(TIME_SCALE)
# Let the container's RViz open a window on this desktop (same user, local only).
XHOST       = -@xhost +SI:localuser:$$(id -un) >/dev/null 2>&1

ros-setup:
	$(COMPOSE) build

ros-image:
	@docker image inspect $(ROS_IMAGE) >/dev/null 2>&1 || $(COMPOSE) build

ros-build: ros-image
	$(ROS_RUN) bash -c 'cd ros2_ws && colcon build --symlink-install --event-handlers console_cohesion+'

ros-shell: ros-image
	$(XHOST)
	$(ROS_RUN) bash

ros-up: ros-image
	$(XHOST)
	$(COMPOSE) up -d ros2

ros-down:
	$(COMPOSE) down

ros-test: ros-build
	$(ROS_RUN) bash -c 'cd ros2_ws && (colcon test --event-handlers console_direct+ || true) && colcon test-result --verbose'

ros-sim: ros-build
	$(XHOST)
	$(ROS_RUN) $(ROS_LAUNCH) sim:=true

ros-run: ros-build
	@echo "!! Execute in RViz moves the REAL robot via $(URL). Hand on the e-stop. !!"
	$(XHOST)
	$(ROS_RUN) $(ROS_LAUNCH) sim:=false url:=$(URL)

ros-clean:
	rm -rf ros2_ws/build ros2_ws/install ros2_ws/log

# ---------------------------------------------------------------- MuJoCo, desk only
install-sim: $(BIN)/python
	$(BIN)/pip install -e ".[dev,sim]"

UR_SHARE := /opt/ros/humble/share/ur_description
mujoco-model: ros-image
	mkdir -p data/ur20_mujoco/visual
	$(ROS_RUN) bash -c 'xacro $(UR_SHARE)/urdf/ur.urdf.xacro name:=ur20 ur_type:=ur20 \
		> data/ur20_mujoco/ur20.urdf && cp $(UR_SHARE)/meshes/ur20/collision/*.stl data/ur20_mujoco/ \
		&& cp $(UR_SHARE)/meshes/ur20/visual/* data/ur20_mujoco/visual/'
	PYTHONPATH= $(BIN)/python scripts/ur20_mujoco.py

MUJOCO_PORT ?= 8081
MUJOCO_URL  := http://localhost:$(MUJOCO_PORT)
MUJOCO_ARGS ?=

mujoco: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell --port $(MUJOCO_PORT) $(MUJOCO_ARGS)

mujoco-headless: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell --port $(MUJOCO_PORT) --headless $(MUJOCO_ARGS)

mujoco-door: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.door_demo $(MUJOCO_ARGS)

door-cell: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.door_cell

door-plan: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.door_plan $(DOOR_PLAN_ARGS)

mujoco-knob: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.knob_demo $(MUJOCO_ARGS)

mujoco-knob-cell: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell --port $(MUJOCO_PORT) --knob $(MUJOCO_ARGS)

knob-plan: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.knob_plan $(KNOB_PLAN_ARGS)

# KNOB_SWEEP_ARGS="--told 0 10 0 --adapt on": these errors only (mm, mm, deg)
knob-sweep: data/ur20_mujoco/ur20.xml
	PYTHONPATH= MUJOCO_GL=egl $(BIN)/python -m mujoco_cell.knob_sweep $(KNOB_SWEEP_ARGS)

# the knob task, against any hardware server: the cell (make mujoco-knob-cell) or the robot (YOUR SLOT)
knob:
	$(BIN)/python -m team_solution.knob --url $(URL) $(KNOB_ARGS)

# the knob task, then the door's arc swept in free air: the force estimate's drift to DRIFT_FILE
# (the next run: KNOB_ARGS="... --drift $(DRIFT_FILE)")
knob-drift:
	$(BIN)/python -m team_solution.knob --url $(URL) --measure-drift $(DRIFT_FILE) $(KNOB_ARGS)

# how good ICP is: fit recorded captures, compare with the actual pose (team_solution.icp_check),
# then show it in RViz with the robot (MoveIt, SimHardware: nothing moves the robot)
icp-check:
	PYTHONPATH= $(BIN)/python -m team_solution.icp_check $(ICP_ARGS) --out $(ICP_VIEW)

icp-view: ros-build
	$(XHOST)
	$(ROS_RUN) bash -c 'ros2 run team_green_ros fit_view $(ICP_VIEW) & $(ROS_LAUNCH) sim:=true'

# recorded captures + ICP's fit in RViz, light (no MoveIt): the arm at one capture's joints,
# each capture's depth coloured, the CAD where each fit puts it. ICP runs first (on the host)
CAPTURE ?= data/captures/20261214-101113-live
CAPTURE_POSES ?= live1 live2 live3
CAPTURE_ARM ?= $(firstword $(CAPTURE_POSES))
CAPTURE_FIT ?= data/icp_$(notdir $(CAPTURE)).json
capture-view: ros-build
	PYTHONPATH= $(BIN)/python -m team_solution.icp_check $(CAPTURE) --poses $(CAPTURE_POSES) --out $(CAPTURE_FIT)
	$(XHOST)
	$(ROS_RUN) bash -c 'ros2 launch team_green_ros view.launch.py rviz:=capture.rviz > /dev/null 2>&1 & ros2 run team_green_ros capture_view $(CAPTURE) --poses $(CAPTURE_POSES) --arm $(CAPTURE_ARM) --fit $(CAPTURE_FIT)'

# the knob's side face as a plane + a rough knob, from the 14.12. live poses (moves: asks first)
SIDE_PLANE_ARGS ?=
PLANE_VIEW ?= $$(ls -td data/captures/*-plane 2>/dev/null | head -1)
side-plane:
	$(BIN)/python -m team_solution.side_plane --url $(URL) $(SIDE_PLANE_ARGS)

side-plane-view: ros-build
	$(XHOST)
	$(ROS_RUN) bash -c 'ros2 launch team_green_ros view.launch.py rviz:=plane.rviz > /dev/null 2>&1 & ros2 run team_green_ros plane_view $(PLANE_VIEW)'

# the wrist D455 live in RViz while you move the arm (reads only: rgbd, joints); Enter saves frames
d455-view: ros-build
	$(XHOST)
	$(ROS_RUN) bash -c 'ros2 launch team_green_ros view.launch.py > /dev/null 2>&1 & ros2 run team_green_ros d455_view --url $(URL) $(D455_ARGS)'

# The whole knob task (team_solution.knob_workflow), with RViz showing the
# step, the knob, the hinge and each motion. The face from ICP; WORKFLOW_ARGS="--aruco ...": from
# the marker. Also "--confirm --scale 0.1", "--find-only", "--near-look"
WORKFLOW_ARGS ?=
knob-workflow: ros-build
	$(XHOST)
	$(ROS_RUN) bash -c 'ros2 launch team_green_ros view.launch.py rviz:=workflow.rviz > /dev/null 2>&1 & ros2 run team_green_ros knob_workflow --url $(URL) $(WORKFLOW_ARGS)'

# The knob workflow, then the latch on the table (team_solution.latch_workflow), in the MuJoCo
# cell with the latch (mujoco_cell.latch_demo, port 8082): one command, the window shows it.
# LATCH_ARGS="--aruco" (the knob's face from its marker), "--headless --rate 3", "--confirm"
LATCH_ARGS ?=
latch-sim: data/ur20_mujoco/ur20.xml
	PYTHONPATH= $(BIN)/python -m mujoco_cell.latch_demo $(LATCH_ARGS)

# The same, shown in RViz too (knob_workflow --latch: the rough knob, the knob, the hinge from the
# force, the way on, the inner face): the MuJoCo window serves the cell (latch_demo --serve,
# LATCH_SIM_ARGS="--rate 2"), RViz's node runs the workflow against it. LATCH_ARGS as above
# (the workflow's: "--aruco", "--confirm", ...); ROS_DOMAIN_ID=43 if another RViz runs.
LATCH_PORT ?= 8082
LATCH_SIM_ARGS ?=
latch-sim-rviz: ros-build data/ur20_mujoco/ur20.xml
	$(XHOST)
	PYTHONPATH= $(BIN)/python -m mujoco_cell.latch_demo --serve --port $(LATCH_PORT) $(LATCH_SIM_ARGS) & sim=$$!; \
	trap 'kill $$sim 2>/dev/null' EXIT INT TERM; \
	until curl -sf http://localhost:$(LATCH_PORT)/api/info > /dev/null; do \
		kill -0 $$sim 2>/dev/null || exit 1; sleep 1; done; \
	$(ROS_RUN) bash -c 'ros2 launch team_green_ros view.launch.py rviz:=workflow.rviz > /dev/null 2>&1 & ros2 run team_green_ros knob_workflow --latch --url http://localhost:$(LATCH_PORT) $(LATCH_ARGS)'

knob-moveit: ros-build
	$(ROS_RUN) ros2 run team_green_ros knob_task --url $(URL) $(KNOB_ARGS)

data/ur20_mujoco/ur20.xml:
	$(MAKE) mujoco-model

# The door task with its free moves planned by MoveIt: needs `make ros-mujoco` (or, in your
# slot, `make ros-run`) running in another terminal. URL: the cell or the robot's server.
door-moveit: ros-build
	$(ROS_RUN) ros2 run team_green_ros door_task --url $(URL) $(DOOR_ARGS)

# MoveIt's Execute goes to the MuJoCo cell (start `make mujoco` first)
ros-mujoco: ros-build
	$(XHOST)
	$(ROS_RUN) $(ROS_LAUNCH) sim:=false url:=$(MUJOCO_URL)

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -prune -exec rm -rf {} +
