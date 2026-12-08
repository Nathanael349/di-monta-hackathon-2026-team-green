VENV ?= .venv
BIN  := $(VENV)/bin
URL  ?= http://localhost:8080

.PHONY: help install check lint format test run dry-run gui sim sim-dry-run update-hw hooks clean \
        docker-build docker-shell docker-moveit mujoco-model latch latch-view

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

test:
	$(BIN)/pytest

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

# ROS 2 + MoveIt in Docker, own PC only
COMPOSE = HOST_UID=$$(id -u) HOST_GID=$$(id -g) \
          RENDER_GID=$$(getent group render | cut -d: -f3) docker compose
# let your own user's processes (the container) open windows
XAUTH = -xhost +SI:localuser:$$(id -un) >/dev/null 2>&1

docker-build:
	$(COMPOSE) build

docker-shell:
	$(XAUTH)
	$(COMPOSE) run --rm ros bash

docker-moveit:
	$(XAUTH)
	$(COMPOSE) run --rm ros bash docker/moveit_sim.sh

mujoco-model:
	$(COMPOSE) run --rm ros python docker/ur20_mujoco.py

latch:
	$(BIN)/python scripts/latch_physics.py

latch-view:
	$(BIN)/python scripts/latch_physics.py --view

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -prune -exec rm -rf {} +
