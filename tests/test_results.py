import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fedmed import results


def _run() -> results.RunResult:
    return results.RunResult(
        config={"kind": "federation", "split": "iid", "seed": 1, "learning-rate": 0.05, "flag": True},
        rounds=[
            results.RoundRecord(round=0, global_accuracy=0.1, global_loss=2.1),
            results.RoundRecord(
                round=1, global_accuracy=0.7, global_loss=0.8, hospital_accuracy={"0": 0.6, "1": 0.8}
            ),
        ],
        energy_kwh=0.0123,
    )


def test_write_then_read_gives_back_the_same_run(tmp_path: Path) -> None:
    run = _run()
    path = tmp_path / "nested" / "run.json"
    results.write(run, path)
    assert results.read(path) == run
    assert results.read_all(tmp_path / "nested") == [run]


def test_config_values_keep_their_types_through_json(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    results.write(_run(), path)
    config = results.read(path).config
    assert config["seed"] == 1
    assert type(config["seed"]) is int
    assert config["flag"] is True
    assert type(config["learning-rate"]) is float


@pytest.mark.parametrize(
    ("field", "value"),
    [("global_accuracy", 1.5), ("global_loss", -1.0), ("round", -1), ("unexpected", 0)],
)
def test_reading_a_malformed_results_file_fails_loudly(tmp_path: Path, field: str, value: float) -> None:
    data = json.loads(_run().model_dump_json())
    data["rounds"][0][field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        results.read(path)


def test_rounds_out_of_order_are_rejected_on_write(tmp_path: Path) -> None:
    run = _run()
    run.rounds.append(results.RoundRecord(round=1, global_accuracy=0.7, global_loss=0.8))
    with pytest.raises(ValidationError):
        results.write(run, tmp_path / "run.json")


def test_infinite_epsilon_survives_the_json_round_trip(tmp_path: Path) -> None:
    run = results.RunResult(config={"epsilon": float("inf")})
    path = tmp_path / "run.json"
    results.write(run, path)
    assert results.read(path).config["epsilon"] == float("inf")


def test_run_name_uses_the_settings_that_vary() -> None:
    config: dict[str, results.ConfigValue] = {
        "kind": "federation",
        "dataset": "bloodmnist",
        "split": "non-iid",
        "strategy": "fedavg",
        "seed": 2,
    }
    assert results.run_name(config | {"epsilon": 4.0}) == "federation-bloodmnist-non-iid-fedavg-eps4-seed2"
    assert (
        results.run_name(config | {"epsilon": float("inf")})
        == "federation-bloodmnist-non-iid-fedavg-epsinf-seed2"
    )
    fedprox = config | {"strategy": "fedprox", "proximal-mu": 0.1, "epsilon": float("inf")}
    assert results.run_name(fedprox) == "federation-bloodmnist-non-iid-fedprox-mu0.1-epsinf-seed2"
