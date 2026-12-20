.PHONY: setup lint format typecheck test cov ecg eeg mri all report readme clean

UV ?= uv
# Extra arguments for medml, e.g. make ecg ARGS="--set train.epochs=5"
ARGS ?=

setup:
	$(UV) sync --all-groups
	$(UV) run pre-commit install

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

format:
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

typecheck:
	$(UV) run mypy

test:
	$(UV) run pytest

cov:
	$(UV) run pytest --cov=medml --cov-report=term-missing

# Full pipelines: download -> clean -> preprocess -> eda -> baseline -> train -> evaluate -> report
ecg:
	$(UV) run medml ecg all $(ARGS)

eeg:
	$(UV) run medml eeg all $(ARGS)
	$(UV) run medml eeg train --config configs/eeg_cnn_only.yaml
	$(UV) run medml eeg evaluate --config configs/eeg_cnn_only.yaml
	$(UV) run medml eeg report $(ARGS)

mri:
	$(UV) run medml mri all $(ARGS)

all: ecg eeg mri

# Regenerate figures and RESULTS.md from existing artifacts (no training).
report:
	$(UV) run medml ecg report
	$(UV) run medml eeg report
	$(UV) run medml mri report
	$(UV) run medml readme

# Rewrite the README results section (tables and figures) from reports/.
readme:
	$(UV) run medml readme

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov coverage.xml
