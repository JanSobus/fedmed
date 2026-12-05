"""The run configuration from `[tool.flwr.app.config]`, validated on entry.

Flower hands every app an untyped `context.run_config`. Validating it here means a
typo such as `split="noniid"` stops the run at once with a clear message, rather
than failing deep inside a Hospital.
"""

import math
import tomllib
from pathlib import Path
from typing import ClassVar, Literal

from flwr.app import Context
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from fedmed.data import DatasetName


class RunSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, alias_generator=lambda name: name.replace("_", "-")
    )

    dataset: DatasetName
    split: Literal["iid", "non-iid"]
    alpha: PositiveFloat
    """Dirichlet concentration, used only by the Non-IID split."""
    strategy: Literal["fedavg"]
    epsilon: PositiveFloat
    """Privacy budget per Hospital for Patient-level DP; inf disables DP."""
    seed: int = Field(ge=0)
    num_rounds: PositiveInt
    num_hospitals: int = Field(ge=2)
    local_epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    momentum: float = Field(ge=0.0, lt=1.0)
    threads_per_hospital: PositiveInt
    runs_dir: str

    @property
    def split_alpha(self) -> float | None:
        """The Dirichlet alpha to split with, or None for IID."""
        return self.alpha if self.split == "non-iid" else None

    @property
    def dp_enabled(self) -> bool:
        return math.isfinite(self.epsilon)

    @classmethod
    def from_context(cls, context: Context) -> "RunSettings":
        return cls.model_validate(dict(context.run_config))

    @classmethod
    def from_pyproject(cls, path: Path, **overrides: object) -> "RunSettings":
        """The defaults in `[tool.flwr.app.config]`, so code outside Flower shares one source of truth."""
        with path.open("rb") as f:
            config = dict(tomllib.load(f)["tool"]["flwr"]["app"]["config"])
        return cls.model_validate(config | {k.replace("_", "-"): v for k, v in overrides.items()})
