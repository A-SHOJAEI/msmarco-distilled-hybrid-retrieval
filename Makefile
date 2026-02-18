SHELL := /usr/bin/env bash

BOOTSTRAP_PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
VENV_PYTHON := $(VENV)/bin/python
GET_PIP_URL := https://bootstrap.pypa.io/get-pip.py
CONFIG ?= configs/full.yaml

.PHONY: setup data train eval report experiment all clean

setup:
	@if [[ ! -x "$(VENV_PYTHON)" ]]; then \
		echo "Creating virtualenv without pip at $(VENV)"; \
		rm -rf "$(VENV)"; \
		"$(BOOTSTRAP_PYTHON)" -m venv --without-pip "$(VENV)"; \
	fi
	@if [[ ! -x "$(VENV_PYTHON)" ]]; then \
		echo "Error: virtualenv creation failed; missing interpreter at $(VENV_PYTHON)" >&2; \
		exit 1; \
	fi
	@if [[ ! -x "$(PIP)" ]]; then \
		echo "Bootstrapping pip with get-pip.py"; \
		TMP_FILE="$$(mktemp)"; \
		if command -v curl >/dev/null 2>&1; then \
			curl -fsSL "$(GET_PIP_URL)" -o "$$TMP_FILE"; \
		elif command -v wget >/dev/null 2>&1; then \
			wget -qO "$$TMP_FILE" "$(GET_PIP_URL)"; \
		else \
			echo "Error: neither curl nor wget found; cannot download get-pip.py" >&2; \
			exit 1; \
		fi; \
		"$(VENV_PYTHON)" "$$TMP_FILE"; \
		rm -f "$$TMP_FILE"; \
	fi
	@"$(PIP)" install --upgrade pip setuptools wheel
	@"$(PIP)" install -r requirements.txt

data:
	@PYTHONPATH=src "$(VENV_PYTHON)" scripts/data.py --config "$(CONFIG)"

train:
	@PYTHONPATH=src "$(VENV_PYTHON)" scripts/train.py --config "$(CONFIG)"

eval:
	@PYTHONPATH=src "$(VENV_PYTHON)" scripts/evaluate.py --config "$(CONFIG)"

report:
	@PYTHONPATH=src "$(VENV_PYTHON)" scripts/report.py --results artifacts/results.json --output artifacts/report.md

experiment:
	@"$(VENV_PYTHON)" scripts/run_experiment.py

all: setup data train eval report

clean:
	rm -rf artifacts checkpoints data/processed
