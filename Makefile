.PHONY: install test lint run eval stats simulate

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

run:
	citewise run "How will electric vehicle adoption impact global CO2 emissions over the next 20 years?"

eval:
	citewise-eval

stats:
	citewise stats

simulate:
	citewise simulate
