"""The results file: one JSON document per run, read back by the plots."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypedDict, cast

type ConfigValue = str | int | float | bool


@dataclass
class RoundRecord:
    """Measurements taken by the Server at the end of one Round."""

    round: int
    global_accuracy: float
    global_loss: float


@dataclass
class RunResult:
    """Everything one run produced: how it was configured and what it measured."""

    config: dict[str, ConfigValue]
    rounds: list[RoundRecord] = field(default_factory=lambda: [])
    energy_kwh: float | None = None

    @classmethod
    def from_json(cls, text: str) -> "RunResult":
        data = cast(_RunResultJson, json.loads(text))
        return cls(
            config=data["config"],
            rounds=[RoundRecord(**r) for r in data["rounds"]],
            energy_kwh=data["energy_kwh"],
        )


class _RoundRecordJson(TypedDict):
    round: int
    global_accuracy: float
    global_loss: float


class _RunResultJson(TypedDict):
    config: dict[str, ConfigValue]
    rounds: list[_RoundRecordJson]
    energy_kwh: float | None


def write(result: RunResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")


def read(path: Path) -> RunResult:
    return RunResult.from_json(path.read_text(encoding="utf-8"))


def read_all(runs_dir: Path) -> list[RunResult]:
    return [read(p) for p in sorted(runs_dir.glob("*.json"))]


def run_name(config: dict[str, ConfigValue]) -> str:
    """A file-name-safe identifier for a run, built from the settings that vary."""
    keys = ("kind", "dataset", "split", "strategy", "seed")
    return "-".join(f"{config[k]}" for k in keys if k in config)
