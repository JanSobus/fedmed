"""Shared fixtures. pytest's rootdir is the folder of pyproject.toml, which holds the pytest config."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def project_root(pytestconfig: pytest.Config) -> Path:
    """The project folder, which also holds the Flower app."""
    return pytestconfig.rootpath


@pytest.fixture(scope="session")
def pyproject(project_root: Path) -> Path:
    """The project's pyproject.toml, whose [tool.flwr.app.config] holds the default run settings."""
    return project_root / "pyproject.toml"
