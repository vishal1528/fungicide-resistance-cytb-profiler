"""Shared pytest fixtures and module loaders for pipeline scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_script_module(module_name: str, filename: str) -> ModuleType:
    """Import a numbered pipeline script from scripts/ by path."""
    script_path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def fetch_mod() -> ModuleType:
    return load_script_module("fetch_cytb", "01_fetch_cytb.py")


@pytest.fixture(scope="session")
def align_mod() -> ModuleType:
    return load_script_module("align_and_screen", "02_align_and_screen.py")


@pytest.fixture(scope="session")
def ml_mod() -> ModuleType:
    return load_script_module("ml_and_plots", "03_ml_and_plots.py")
