"""Smoke tests for Stage 0 project skeleton and environment."""

import importlib
import os
from pathlib import Path


def test_core_dependencies_importable():
    """Verify that all core dependencies pinned in requirements.txt can be imported."""
    modules = [
        "pandas",
        "numpy",
        "streamlit",
        "plotly",
        "sqlite3",
        "sqlalchemy",
        "openpyxl",
        "odf",
        "dotenv",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None, f"Failed to import {mod}"


def test_project_structure_exists():
    """Verify core directory layout matches specification."""
    base_dir = Path(__file__).resolve().parent.parent
    assert (base_dir / "app.py").exists()
    assert (base_dir / "requirements.txt").exists()
    assert (base_dir / "README.md").exists()
    assert (base_dir / ".gitignore").exists()
    assert (base_dir / ".env.example").exists()
    assert (base_dir / ".streamlit" / "config.toml").exists()
    assert (base_dir / "src" / "__init__.py").exists()
    assert (base_dir / "docs" / "methodology.md").exists()
    assert (base_dir / "docs" / "database-design.md").exists()
