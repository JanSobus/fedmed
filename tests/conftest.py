"""Shared fixtures. pytest's rootdir is the folder of pyproject.toml, which holds the pytest config."""

import logging
from collections.abc import Iterator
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


@pytest.fixture(autouse=True)
def fresh_fedmed_logger() -> Iterator[None]:
    """Each test starts with the `fedmed` logger unconfigured, as a new process would.

    `logs.configure` adds its handler only once, bound to the stderr of that moment;
    without this, one test's captured stream would leak into the next.
    """
    logger = logging.getLogger("fedmed")
    saved = logger.handlers[:], logger.level, logger.propagate
    logger.handlers.clear()
    yield
    logger.handlers[:], logger.level, logger.propagate = saved
