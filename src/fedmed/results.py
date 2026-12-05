"""The results file: one JSON document per run, validated when written and when read back."""

from pathlib import Path
from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, model_validator

type ConfigValue = str | int | float | bool
type Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class RoundRecord(BaseModel):
    """Measurements taken by the Server at the end of one Round."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    round: NonNegativeInt
    global_accuracy: Probability
    global_loss: NonNegativeFloat
    hospital_accuracy: dict[str, Probability] = Field(default_factory=dict)
    """Accuracy of the shared model on each Hospital's own held-out images, keyed by Hospital id."""


class RunResult(BaseModel):
    """Everything one run produced: how it was configured and what it measured."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    config: dict[str, ConfigValue]
    rounds: list[RoundRecord] = Field(default_factory=list)
    energy_kwh: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _rounds_are_in_order(self) -> Self:
        numbers = [r.round for r in self.rounds]
        if numbers != sorted(set(numbers)):
            raise ValueError(f"Rounds must be strictly increasing, got {numbers}")
        return self


def write(result: RunResult, path: Path) -> None:
    validated = RunResult.model_validate(result.model_dump())  # catches in-place mutations of rounds
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")


def read(path: Path) -> RunResult:
    return RunResult.model_validate_json(path.read_text(encoding="utf-8"))


def read_all(runs_dir: Path) -> list[RunResult]:
    return [read(p) for p in sorted(runs_dir.glob("*.json"))]


def run_name(config: dict[str, ConfigValue]) -> str:
    """A file-name-safe identifier for a run, built from the settings that vary."""
    keys = ("kind", "dataset", "split", "strategy", "seed")
    return "-".join(f"{config[k]}" for k in keys if k in config)
