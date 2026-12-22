PYTHON ?= python3

.PHONY: lint test build doctor download serve docker-build

lint:
	ruff check src tests tools

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -v

build:
	$(PYTHON) -m build && twine check dist/*

doctor:
	PYTHONPATH=src $(PYTHON) -m mhr_mocap doctor

download:
	PYTHONPATH=src $(PYTHON) -m mhr_mocap download --models all

serve:
	PYTHONPATH=src $(PYTHON) -m mhr_mocap serve --host 0.0.0.0 --port 8080 --work-dir ./jobs

docker-build:
	docker build -t mhr-mocap:latest .
