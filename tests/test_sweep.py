from pathlib import Path

from fedmed import sweep
from fedmed.federation.launch import Overrides, run_config
from fedmed.federation.settings import RunSettings

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_grid_covers_every_planned_configuration() -> None:
    grid = sweep.configurations()
    assert len(grid) == 10  # 2 splits x {FedAvg, FedProx, FedAvg float16} + 4 privacy budgets
    dp = [c for c in grid if "epsilon" in c]
    assert sorted(float(c["epsilon"]) for c in dp) == [1.0, 2.0, 4.0, 8.0]
    assert all(c["split"] == "non-iid" and c["strategy"] == "fedavg" for c in dp)


def test_every_configuration_and_seed_is_valid_and_has_its_own_results_file() -> None:
    files: set[Path] = set()
    for seed in (0, 1, 2):
        for overrides in sweep.configurations():
            settings = RunSettings.from_pyproject(PYPROJECT, **overrides, seed=seed)
            files.add(settings.results_path("federation"))
    assert len(files) == 30


def test_run_config_quotes_strings_and_leaves_numbers_bare() -> None:
    overrides: Overrides = {"split": "non-iid", "epsilon": 4.0, "seed": 2}
    assert run_config(overrides) == 'split="non-iid" epsilon=4.0 seed=2'
