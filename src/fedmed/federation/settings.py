"""Typed access to the run configuration in `[tool.flwr.app.config]`."""

from dataclasses import dataclass

from flwr.app import Context

from fedmed.data import DatasetName


@dataclass(frozen=True)
class RunSettings:
    dataset: DatasetName
    split: str
    strategy: str
    seed: int
    num_rounds: int
    num_hospitals: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    threads_per_hospital: int
    runs_dir: str

    @classmethod
    def from_context(cls, context: Context) -> "RunSettings":
        c = context.run_config
        dataset = str(c["dataset"])
        if dataset not in ("bloodmnist", "synthetic"):
            raise ValueError(f"Unknown dataset {dataset!r}")
        return cls(
            dataset=dataset,
            split=str(c["split"]),
            strategy=str(c["strategy"]),
            seed=int(c["seed"]),
            num_rounds=int(c["num-rounds"]),
            num_hospitals=int(c["num-hospitals"]),
            local_epochs=int(c["local-epochs"]),
            batch_size=int(c["batch-size"]),
            learning_rate=float(c["learning-rate"]),
            momentum=float(c["momentum"]),
            threads_per_hospital=int(c["threads-per-hospital"]),
            runs_dir=str(c["runs-dir"]),
        )
