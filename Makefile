.PHONY: setup data lint type test smoke run-all analyze plots clean

PYTHON ?= python
PIP ?= pip

setup:
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	pre-commit install

data:
	$(PYTHON) -m bo_scratch.cli download-data --config configs/experiment.yaml

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
	$(PYTHON) scripts/check_no_leading_underscore.py

type:
	mypy src

test:
	pytest

smoke:
	$(PYTHON) -m bo_scratch.cli download-data --config configs/smoke.yaml
	$(PYTHON) -m bo_scratch.cli run --config configs/smoke.yaml
	$(PYTHON) -m bo_scratch.cli analyze --config configs/smoke.yaml
	$(PYTHON) -m bo_scratch.cli plots --config configs/smoke.yaml
	$(PYTHON) -m bo_scratch.cli holdout-eval --config configs/smoke.yaml

run-all:
	$(PYTHON) -m bo_scratch.cli download-data
	$(PYTHON) -m bo_scratch.cli run
	$(PYTHON) -m bo_scratch.cli analyze
	$(PYTHON) -m bo_scratch.cli plots
	$(PYTHON) -m bo_scratch.cli optuna-figures
	$(PYTHON) -m bo_scratch.cli holdout-eval

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache
