"""The full experiment grid: one `flwr run` per Federation configuration and seed.

Each run's ServerApp writes its own results file (with energy and traffic), so the
sweep only launches runs and skips those whose results file already exists. That
makes an interrupted sweep resumable by running it again.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

from fedmed import results
from fedmed.federation.settings import RunSettings

type Overrides = dict[str, str | float]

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


def run_config(overrides: Overrides) -> str:
    """Overrides in the syntax of `flwr run --run-config`: strings quoted, numbers bare."""
    return " ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v!r}" for k, v in overrides.items())


def expected_results_file(settings: RunSettings) -> Path:
    """Where the ServerApp will write this run's results (mirrors its run naming)."""
    config = {"kind": "federation", **settings.model_dump(by_alias=True, exclude={"runs_dir"})}
    return Path(settings.runs_dir) / f"{results.run_name(config)}.json"


def run(pyproject: Path, seeds: list[int], force: bool) -> None:
    """Launch every configuration x seed not yet done. Run from the project root."""
    flwr = shutil.which("flwr")
    if flwr is None:
        raise SystemExit("flwr CLI not found; run with `uv run fedmed sweep`")
    # Flower's CLI needs UTF-8 on the Windows console, and re-installing the app's
    # dependencies before every run adds ~100 s; both are set for every launch.
    env = os.environ | {"PYTHONUTF8": "1", "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1"}
    jobs = [(c | {"seed": s}) for s in seeds for c in configurations()]
    for i, overrides in enumerate(jobs, start=1):
        settings = RunSettings.from_pyproject(pyproject, **overrides)
        hospitals, threads = settings.num_hospitals, settings.threads_per_hospital
        federation = f"num-supernodes={hospitals} client-resources-num-cpus={threads}"
        path = expected_results_file(settings)
        prefix = f"[{i}/{len(jobs)}] {path.stem}"
        if path.exists() and not force:
            print(f"{prefix}: skip (results file exists)")
            continue
        start = time.monotonic()
        completed = subprocess.run(
            [
                flwr,
                "run",
                str(pyproject.parent),
                "--stream",
                "--run-config",
                run_config(overrides),
                "--federation-config",
                federation,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not path.exists():
            print(completed.stdout[-2000:] + completed.stderr[-2000:])
            raise SystemExit(f"{prefix}: failed (exit code {completed.returncode})")
        accuracy = results.read(path).rounds[-1].global_accuracy
        print(f"{prefix}: Global accuracy {accuracy:.3f} ({time.monotonic() - start:.0f} s)")
