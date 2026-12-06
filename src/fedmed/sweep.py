"""The full experiment grid: one `flwr run` per Federation configuration and seed.

Each run's ServerApp writes its own results file (with energy and Communication volume), so the
sweep only launches runs and skips those whose results file already exists. That
makes an interrupted sweep resumable by running it again.
"""

import logging
import time
from pathlib import Path

from fedmed import results
from fedmed.federation.launch import Overrides, flwr_run
from fedmed.federation.settings import RunSettings

logger = logging.getLogger(__name__)

EPSILONS = (1.0, 2.0, 4.0, 8.0)


def configurations() -> list[Overrides]:
    """Every Federation configuration in the experiment grid (without the seed)."""
    grid: list[Overrides] = []
    for split in ("non-iid", "iid"):
        grid.append({"split": split, "strategy": "fedavg"})
        grid.append({"split": split, "strategy": "fedprox"})
        grid.append({"split": split, "strategy": "fedavg", "precision": "float16"})
    grid += [{"split": "non-iid", "strategy": "fedavg", "epsilon": e} for e in EPSILONS]
    return grid


def run(pyproject: Path, seeds: list[int], force: bool) -> None:
    """Launch every configuration x seed not yet done. Run from the project root."""
    jobs = [(c | {"seed": s}) for s in seeds for c in configurations()]
    for i, overrides in enumerate(jobs, start=1):
        settings = RunSettings.from_pyproject(pyproject, **overrides)
        path = settings.results_path("federation")
        prefix = f"[{i}/{len(jobs)}] {path.stem}"
        if path.exists() and not force:
            logger.info("%s: skip (results file exists)", prefix)
            continue
        start = time.monotonic()
        completed = flwr_run(
            pyproject.parent, overrides, settings.num_hospitals, settings.threads_per_hospital
        )
        if completed.returncode != 0 or not path.exists():
            output = completed.stdout[-2000:] + completed.stderr[-2000:]
            logger.error("%s: flwr run output\n%s", prefix, output)
            raise SystemExit(f"{prefix}: failed (exit code {completed.returncode})")
        accuracy = results.read(path).final.global_accuracy
        logger.info("%s: Global accuracy %.3f (%.0f s)", prefix, accuracy, time.monotonic() - start)
