"""Launching one Federation run with Flower's CLI (`flwr run`), for the sweep and the end-to-end test."""

import os
import shutil
import subprocess
from pathlib import Path

type Overrides = dict[str, str | float]

FLWR_ENV = {"PYTHONUTF8": "1", "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1"}
"""Flower's CLI needs UTF-8 on the Windows console, and reinstalling the app's
dependencies before every run would add ~100 s."""


def run_config(overrides: Overrides) -> str:
    """Overrides in the syntax of `flwr run --run-config`: strings quoted, numbers bare."""
    return " ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v!r}" for k, v in overrides.items())


def flwr_run(
    project: Path,
    overrides: Overrides,
    num_hospitals: int,
    threads_per_hospital: int,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the Flower app in `project` once in simulation, with one SuperNode per Hospital."""
    flwr = shutil.which("flwr")
    if flwr is None:
        raise RuntimeError("flwr CLI not found; run inside the project environment (`uv run ...`)")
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
        text=True,
        timeout=timeout,
        check=False,
    )
