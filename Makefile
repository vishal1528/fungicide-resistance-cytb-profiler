PYTHON ?= .venv/Scripts/python.exe
PYTEST ?= .venv/Scripts/pytest.exe

.PHONY: help install run test test-offline clean

help:
	@echo "Available targets:"
	@echo "  install       Install pinned dependencies into .venv"
	@echo "  run           Run full end-to-end pipeline"
	@echo "  test          Run full pytest suite (including live NCBI checks)"
	@echo "  test-offline  Run offline pytest checks only"
	@echo "  clean         Remove generated data/ and results/ directories"

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) run_pipeline.py

test:
	$(PYTEST) -v

test-offline:
	$(PYTEST) -v -m "not ncbi"

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('data'), pathlib.Path('results')]]"
