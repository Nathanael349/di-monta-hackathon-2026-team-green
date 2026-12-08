VENV ?= .venv
BIN  := $(VENV)/bin
URL  ?= http://localhost:8080

.PHONY: help install check lint format test run dry-run gui sim sim-dry-run update-hw hooks clean
.PHONY: ros-setup ros-image ros-build ros-shell ros-up ros-down ros-test ros-sim ros-run ros-clean
.PHONY: docker-build docker-shell docker-moveit mujoco-model latch latch-view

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
	@echo "make docker-build   ROS 2 + MoveIt image (own PC, see docs/ros.md)"
	@echo "make docker-shell   a shell in that image"
	@echo "make docker-moveit  MoveIt + RViz with a pretend UR20"
	@echo "make mujoco-model   UR20 for MuJoCo in data/ur20_mujoco/"
	@echo "make latch          door + floor catch physics (latch-view: watch one case)"

$(BIN)/python:
	python3 -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip

install: $(BIN)/python
	$(BIN)/pip install -e ".[dev]"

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
ROS_IMAGE  := team-green/ros2:jazzy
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

# ROS 2 + MoveIt in Docker, own PC only
DOCKER_COMPOSE = HOST_UID=$$(id -u) HOST_GID=$$(id -g) \
          RENDER_GID=$$(getent group render | cut -d: -f3) docker compose
# let your own user's processes (the container) open windows
XAUTH = -xhost +SI:localuser:$$(id -un) >/dev/null 2>&1

docker-build:
	$(DOCKER_COMPOSE) build

docker-shell:
	$(XAUTH)
	$(DOCKER_COMPOSE) run --rm ros bash

docker-moveit:
	$(XAUTH)
	$(DOCKER_COMPOSE) run --rm ros bash docker/moveit_sim.sh

mujoco-model:
	$(DOCKER_COMPOSE) run --rm ros python docker/ur20_mujoco.py

latch:
	$(BIN)/python scripts/latch_physics.py

latch-view:
	$(BIN)/python scripts/latch_physics.py --view

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -prune -exec rm -rf {} +
