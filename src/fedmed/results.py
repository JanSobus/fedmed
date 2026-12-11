"""The results file: one JSON document per run, validated when written and when read back."""

import math
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, model_validator

type ConfigValue = str | int | float | bool
type Probability = Annotated[float, Field(ge=0.0, le=1.0)]

type RunKind = Literal["federation", "centralized", "local-only"]
type Split = Literal["non-iid", "iid"]
"""The Hospital split a run used."""
type Strategy = Literal["fedavg", "fedprox"]
type Precision = Literal["float32", "float16"]
"""Numeric precision of Hospital updates on the Uplink (Update compression)."""
type Engine = Literal["simulation", "deployment"]
"""How a Federation ran: in one process (Simulation) or as separate processes over TLS (Deployment)."""

SPLITS: tuple[Split, ...] = ("non-iid", "iid")
SPLIT_LABELS: dict[Split, str] = {"non-iid": "Non-IID", "iid": "IID"}
STRATEGY_LABELS: dict[Strategy, str] = {"fedavg": "FedAvg", "fedprox": "FedProx"}


def hospital_name(hospital: int) -> str:
    """A Hospital as the README names it: 0 is Hospital A."""
    return f"Hospital {chr(ord('A') + hospital)}"


class RoundRecord(BaseModel):
    """Measurements taken at the end of one Round (by the Server) or, for a baseline, one epoch."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    round: NonNegativeInt
    """The Round number; a baseline records its epoch number here."""
    global_accuracy: Probability
    global_loss: NonNegativeFloat
    hospital_accuracy: dict[str, Probability] = Field(default_factory=dict)
    """Accuracy of the shared model on each Hospital's own held-out images, keyed by Hospital id."""
    class_accuracy: dict[str, Probability] = Field(default_factory=dict)
    """Global accuracy per class (recall on the official test set), keyed by class index."""
    downlink_bytes: dict[str, NonNegativeInt] = Field(default_factory=dict)
    """Training payload the Server sent each Hospital this Round (shared model plus config)."""
    uplink_bytes: dict[str, NonNegativeInt] = Field(default_factory=dict)
    """Training payload each Hospital sent the Server this Round (Hospital update plus metrics)."""
    budget_spent: dict[str, NonNegativeFloat] = Field(default_factory=dict)
    """Privacy budget (epsilon) each Hospital has spent so far (Patient-level DP runs only)."""


class Energy(BaseModel):
    """Energy the machine used during a run, as CodeCarbon reported it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    cpu_kwh: NonNegativeFloat
    ram_kwh: NonNegativeFloat
    duration_s: NonNegativeFloat
    cpu_method: str
    """How CPU power was obtained, e.g. "CPU(Windows Emi)" (measured) or a TDP-based estimate."""
    ram_method: str

    @property
    def total_kwh(self) -> float:
        return self.cpu_kwh + self.ram_kwh


class RunKey(BaseModel):
    """The settings that tell runs apart, typed and with defaults filled in for baselines."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    kind: RunKind
    split: Split
    seed: NonNegativeInt = 0
    strategy: Strategy | None = None
    """None for the baselines, which have no aggregation strategy."""
    precision: Precision = "float32"
    epsilon: float = math.inf
    """The Privacy budget per Hospital; inf when no Patient-level DP was used (always for the baselines)."""
    hospital: NonNegativeInt | None = None
    """The Hospital a Local-only baseline belongs to; None otherwise."""

    @classmethod
    def of(cls, config: dict[str, ConfigValue]) -> Self:
        """The key of a results file's configuration, validated (an unknown split fails here)."""
        return cls.model_validate({k: config[k] for k in cls.model_fields if k in config})


class RunResult(BaseModel):
    """Everything one run produced: how it was configured and what it measured."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", validate_assignment=True, ser_json_inf_nan="constants"
    )

    config: dict[str, ConfigValue]
    rounds: list[RoundRecord] = Field(default_factory=list)
    hospital_noise_multiplier: dict[str, NonNegativeFloat] = Field(default_factory=dict)
    """DP-SGD noise multiplier each Hospital calibrated for its Privacy budget."""
    energy: Energy | None = None
    """Energy used from the start of training to the end of the last Round."""

    @property
    def key(self) -> RunKey:
        return RunKey.of(self.config)

    @property
    def final(self) -> RoundRecord:
        """The measurements after the last Round (or epoch)."""
        return self.rounds[-1]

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


def select(
    runs: list[RunResult],
    kind: RunKind = "federation",
    split: Split = "non-iid",
    *,
    strategy: Strategy | None = None,
    precision: Precision = "float32",
    epsilon: float = math.inf,
) -> list[RunResult]:
    """The runs of one configuration, across seeds (and Hospitals, for Local-only).

    Defaults pick runs without DP or Update compression. Federation runs need a `strategy`.
    """
    wanted = {"kind": kind, "split": split, "strategy": strategy, "precision": precision, "epsilon": epsilon}
    return [r for r in runs if r.key.model_dump(include=set(wanted)) == wanted]


def run_name(config: dict[str, ConfigValue]) -> str:
    """A file-name-safe identifier for a run, built from the settings that vary."""
    parts = [f"{config['kind']}"]
    if config.get("engine") == "deployment":
        parts.append("deployment")
    parts += [f"{config[k]}" for k in ("dataset", "split", "strategy") if k in config]
    if config.get("strategy") == "fedprox":
        parts.append(f"mu{config['proximal-mu']:g}")
    if config.get("precision") == "float16":
        parts.append("fp16")
    if "epsilon" in config:
        parts.append(f"eps{config['epsilon']:g}")
    if "hospital" in config:
        parts.append(f"h{config['hospital']}")
    if "seed" in config:
        parts.append(f"seed{config['seed']}")
    return "-".join(parts)


MB = 1_000_000


def cumulative_mb(run: RunResult) -> list[float]:
    """Communication volume (Downlink plus Uplink, all Hospitals) sent up to the end of each Round, in MB."""
    total = 0
    sent: list[float] = []
    for record in run.rounds:
        total += sum(record.downlink_bytes.values()) + sum(record.uplink_bytes.values())
        sent.append(total / MB)
    return sent


def mb_to_reach(run: RunResult, target: float) -> float | None:
    """Communication volume needed until Global accuracy first reaches `target`; None if it never does."""
    for record, sent in zip(run.rounds, cumulative_mb(run), strict=True):
        if record.global_accuracy >= target:
            return sent
    return None
