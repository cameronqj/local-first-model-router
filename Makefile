.PHONY: install test lint check demo run clean

install:
	python3 -m pip install -e .

dev:
	python3 -m pip install -e ".[dev]"

test:
	python3 -m pytest

lint:
	python3 -m ruff check .

check: lint test

demo:
	python3 -m local_first_model_router.cli demo

run:
	python3 -m local_first_model_router.cli serve

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
