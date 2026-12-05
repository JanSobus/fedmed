from pathlib import Path

from fedmed import results


def test_write_then_read_gives_back_the_same_run(tmp_path: Path) -> None:
    run = results.RunResult(
        config={"kind": "federation", "split": "iid", "seed": 1, "learning-rate": 0.05, "flag": True},
        rounds=[
            results.RoundRecord(round=0, global_accuracy=0.1, global_loss=2.1),
            results.RoundRecord(round=1, global_accuracy=0.7, global_loss=0.8),
        ],
        energy_kwh=0.0123,
    )
    path = tmp_path / "nested" / "run.json"
    results.write(run, path)
    assert results.read(path) == run
    assert results.read_all(tmp_path / "nested") == [run]


def test_run_name_uses_the_settings_that_vary() -> None:
    name = results.run_name({"kind": "federation", "dataset": "bloodmnist", "split": "iid", "seed": 2})
    assert name == "federation-bloodmnist-iid-2"
