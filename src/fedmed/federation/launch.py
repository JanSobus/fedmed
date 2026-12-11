"""Launching one Federation run with Flower's CLI (`flwr run`), for the sweep and the end-to-end test."""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

type Overrides = dict[str, str | float]

FLWR_ENV = {"PYTHONUTF8": "1", "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1"}
"""Flower's CLI needs UTF-8 on the Windows console, and reinstalling the app's
dependencies before every run would add ~100 s."""


def run_config(overrides: Overrides) -> str:
    """Overrides in the syntax of `flwr run --run-config`: strings quoted, numbers bare."""
    return " ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v!r}" for k, v in overrides.items())


def parse_run_config(text: str) -> Overrides:
    """The inverse of `run_config`: `k=v` pairs with TOML values, as `flwr run --run-config` takes them."""
    overrides: Overrides = {}
    for key, value in re.findall(r'([\w-]+)=("[^"]*"|\S+)', text):
        parsed: object = tomllib.loads(f"v = {value}")["v"]
        if not isinstance(parsed, str | int | float):
            raise ValueError(f"run-config value for {key} must be a string or a number, got {value}")
        overrides[key] = parsed
    return overrides


def executable(name: str) -> str:
    """The path of one of Flower's command-line programs in the project environment."""
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(f"{name} not found; run inside the project environment (`uv run ...`)")
    return found


def flwr_run(
    project: Path,
    overrides: Overrides,
    num_hospitals: int,
    threads_per_hospital: int,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the Flower app in `project` once in simulation, with one SuperNode per Hospital."""
    flwr = executable("flwr")
    federation = f"num-supernodes={num_hospitals} client-resources-num-cpus={threads_per_hospital}"
    return subprocess.run(
        [
            flwr,
            "run",
            str(project),
            "--stream",
            "--run-config",
            run_config(overrides),
            "--federation-config",
            federation,
        ],
        env=os.environ | FLWR_ENV,
        capture_output=True,
        encoding="utf-8",  # Flower writes UTF-8 (FLWR_ENV); the Windows default is the code page
        errors="replace",
        timeout=timeout,
        check=False,
    )
