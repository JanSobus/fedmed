import json
import math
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
        energy=results.Energy(
            cpu_kwh=0.01, ram_kwh=0.0023, duration_s=60.0, cpu_method="CPU(Windows Emi)", ram_method="RAM()"
        ),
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
    # A Deployment never takes the name of the same configuration run as a Simulation.
    simulated = config | {"epsilon": 4.0, "engine": "simulation"}
    assert results.run_name(simulated) == "federation-bloodmnist-non-iid-fedavg-eps4-seed2"
    deployed = config | {"epsilon": 4.0, "engine": "deployment"}
    assert results.run_name(deployed) == "federation-deployment-bloodmnist-non-iid-fedavg-eps4-seed2"


def test_cumulative_volume_and_volume_to_reach_a_target() -> None:
    def record(n: int, accuracy: float, sent: int) -> results.RoundRecord:
        per_hospital = {"0": sent // 2, "1": sent // 2}
        return results.RoundRecord(
            round=n,
            global_accuracy=accuracy,
            global_loss=1.0,
            downlink_bytes=per_hospital,
            uplink_bytes=per_hospital,
        )

    run = results.RunResult(
        config={}, rounds=[record(0, 0.1, 0), record(1, 0.6, 1_000_000), record(2, 0.9, 1_000_000)]
    )
    assert results.cumulative_mb(run) == [0.0, 2.0, 4.0]
    assert results.mb_to_reach(run, 0.5) == 2.0
    assert results.mb_to_reach(run, 0.9) == 4.0
    assert results.mb_to_reach(run, 0.95) is None


def test_run_key_fills_baseline_defaults() -> None:
    key = results.RunKey.of({"kind": "local-only", "split": "iid", "seed": 2, "hospital": 3})
    assert key == results.RunKey(kind="local-only", split="iid", seed=2, hospital=3)
    assert key.strategy is None
    assert key.precision == "float32"
    assert math.isinf(key.epsilon)


def test_select_picks_one_configuration_across_seeds() -> None:
    def run(**config: results.ConfigValue) -> results.RunResult:
        return results.RunResult(config={"kind": "federation", "split": "non-iid", **config})

    fedavg = [run(strategy="fedavg", seed=s, precision="float32", epsilon=math.inf) for s in (0, 1)]
    others = [
        run(strategy="fedavg", seed=0, precision="float16", epsilon=math.inf),
        run(strategy="fedavg", seed=0, precision="float32", epsilon=4.0),
        run(strategy="fedprox", seed=0, precision="float32", epsilon=math.inf),
        results.RunResult(config={"kind": "centralized", "split": "non-iid", "seed": 0}),
    ]
    runs = fedavg + others
    assert results.select(runs, strategy="fedavg") == fedavg
    assert results.select(runs, strategy="fedavg", epsilon=4.0) == [others[1]]
    assert results.select(runs, strategy="fedavg", precision="float16") == [others[0]]
    assert results.select(runs, "centralized") == [others[3]]
    assert results.select(runs, "centralized", "iid") == []


def test_a_run_key_rejects_an_unknown_split() -> None:
    with pytest.raises(ValueError, match="split"):
        results.RunKey.of({"kind": "federation", "split": "noniid", "strategy": "fedavg"})
