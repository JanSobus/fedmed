from pathlib import Path

from fedmed import baselines, results
from fedmed.data import hospital_data
from fedmed.federation.settings import RunSettings

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _settings() -> RunSettings:
    return RunSettings.from_pyproject(PYPROJECT, dataset="synthetic", num_hospitals=2, num_rounds=2)


def test_centralized_baseline_records_every_epoch_and_both_hospitals() -> None:
    run = baselines.centralized(_settings())
    assert run.config["kind"] == "centralized"
    assert [r.round for r in run.rounds] == [0, 1, 2]
    assert set(run.rounds[-1].hospital_accuracy) == {"0", "1"}
    assert run.rounds[-1].global_accuracy > run.rounds[0].global_accuracy


def test_local_only_baseline_reports_only_its_own_hospital() -> None:
    run = baselines.local_only(_settings(), hospital=1)
    assert run.config["kind"] == "local-only"
    assert run.config["hospital"] == 1
    assert set(run.rounds[-1].hospital_accuracy) == {"1"}


def test_baselines_train_for_as_many_epochs_as_the_federation() -> None:
    settings = RunSettings.from_pyproject(PYPROJECT, dataset="synthetic", num_rounds=3, local_epochs=2)
    assert baselines.centralized_config(settings)["epochs"] == 6


def test_centralized_pools_exactly_the_hospitals_training_images() -> None:
    s = _settings()
    sizes = [
        len(hospital_data(s.dataset, h, s.num_hospitals, s.split_seed, s.split_alpha).train) for h in range(2)
    ]
    pooled = sum(sizes)
    assert pooled < 256  # the synthetic training set, minus the Hospitals' held-out images
    assert pooled == 256 - sum(
        len(hospital_data(s.dataset, h, s.num_hospitals, s.split_seed, s.split_alpha).test) for h in range(2)
    )


def test_training_seed_does_not_change_the_hospital_split() -> None:
    a, b = (RunSettings.from_pyproject(PYPROJECT, dataset="synthetic", seed=s) for s in (0, 1))
    data_a = hospital_data(a.dataset, 0, a.num_hospitals, a.split_seed, a.split_alpha)
    data_b = hospital_data(b.dataset, 0, b.num_hospitals, b.split_seed, b.split_alpha)
    assert bool((data_a.train.labels == data_b.train.labels).all())
    assert len(data_a.test) == len(data_b.test)


def test_run_names_distinguish_baselines_per_hospital() -> None:
    s = _settings()
    names = {results.run_name(baselines.local_only_config(s, h)) for h in range(2)}
    names.add(results.run_name(baselines.centralized_config(s)))
    assert len(names) == 3
