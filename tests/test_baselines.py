from pathlib import Path

from fedmed import baselines, results
from fedmed.federation.settings import RunSettings


def _settings(pyproject: Path) -> RunSettings:
    return RunSettings.from_pyproject(pyproject, dataset="synthetic", num_hospitals=2, num_rounds=2)


def test_centralized_baseline_records_every_epoch_and_both_hospitals(pyproject: Path) -> None:
    run = baselines.centralized(_settings(pyproject))
    assert run.config["kind"] == "centralized"
    assert [r.round for r in run.rounds] == [0, 1, 2]
    assert set(run.rounds[-1].hospital_accuracy) == {"0", "1"}
    assert run.final.global_loss < run.rounds[0].global_loss  # it trains


def test_local_only_baseline_reports_only_its_own_hospital(pyproject: Path) -> None:
    run = baselines.local_only(_settings(pyproject), hospital=1)
    assert run.config["kind"] == "local-only"
    assert run.config["hospital"] == 1
    assert set(run.rounds[-1].hospital_accuracy) == {"1"}


def test_baselines_train_for_as_many_epochs_as_the_federation(pyproject: Path) -> None:
    settings = RunSettings.from_pyproject(pyproject, dataset="synthetic", num_rounds=3, local_epochs=2)
    assert settings.results_config("centralized")["epochs"] == 6
    assert len(baselines.centralized(settings).rounds) == 1 + 6


def test_centralized_pools_exactly_the_hospitals_training_images(pyproject: Path) -> None:
    s = _settings(pyproject)
    pooled = sum(len(s.hospital_data(h).train) for h in range(2))
    assert pooled < 256  # the synthetic training set, minus the Hospitals' held-out images
    assert pooled == 256 - sum(len(s.hospital_data(h).test) for h in range(2))


def test_training_seed_does_not_change_the_hospital_split(pyproject: Path) -> None:
    a, b = (RunSettings.from_pyproject(pyproject, dataset="synthetic", seed=s) for s in (0, 1))
    data_a, data_b = a.hospital_data(0), b.hospital_data(0)
    assert bool((data_a.train.labels == data_b.train.labels).all())
    assert len(data_a.test) == len(data_b.test)


def test_run_names_distinguish_baselines_per_hospital(pyproject: Path) -> None:
    s = _settings(pyproject)
    names = {s.results_path("local-only", h).name for h in range(2)}
    names.add(s.results_path("centralized").name)
    assert len(names) == 3


def test_baseline_results_are_written_under_their_own_name(pyproject: Path) -> None:
    s = RunSettings.from_pyproject(pyproject, dataset="synthetic", num_hospitals=2, num_rounds=1)
    run = baselines.local_only(s, hospital=0)
    assert results.run_name(run.config) + ".json" == s.results_path("local-only", 0).name
