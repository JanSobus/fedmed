"""The run configuration from `[tool.flwr.app.config]`, validated on entry.

Flower hands every app an untyped `context.run_config`. Validating it here means a
typo such as `split="noniid"` stops the run at once with a clear message, rather
than failing deep inside a Hospital.
"""

import math
import tomllib
from pathlib import Path
from typing import ClassVar, Literal, Self

from flwr.app import Context
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from fedmed.data import DatasetName


class RunSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, alias_generator=lambda name: name.replace("_", "-")
    )

    dataset: DatasetName
    split: Literal["iid", "non-iid"]
    alpha: PositiveFloat
    """Dirichlet concentration, used only by the Non-IID split."""
    strategy: Literal["fedavg", "fedprox"]
    proximal_mu: NonNegativeFloat
    """FedProx proximal coefficient mu; ignored by FedAvg."""
    precision: Literal["float32", "float16"]
    """Numeric precision of Hospital updates on the Uplink (Update compression)."""
    epsilon: PositiveFloat
    """Privacy budget per Hospital for Patient-level DP; inf disables DP."""
    split_seed: int = Field(ge=0)
    """Seed of the Hospital split and hold-outs; fixed so Hospitals A-D are the same in every run."""
    seed: int = Field(ge=0)
    """Seed of the training randomness only: initial weights, batch order, DP noise."""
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

    @model_validator(mode="after")
    def _fedprox_is_not_combined_with_dp(self) -> Self:
        # DP-SGD clips and noises per-image gradients; a proximal term added to the loss
        # would be silently dropped by Opacus, so the combination is rejected outright.
        if self.strategy == "fedprox" and self.dp_enabled:
            raise ValueError("FedProx with Patient-level DP is not supported; use FedAvg for DP runs")
        return self

    @classmethod
    def from_context(cls, context: Context) -> "RunSettings":
        return cls.model_validate(dict(context.run_config))

    @classmethod
    def from_pyproject(cls, path: Path, **overrides: object) -> "RunSettings":
        """The defaults in `[tool.flwr.app.config]`, so code outside Flower shares one source of truth."""
        with path.open("rb") as f:
            config = dict(tomllib.load(f)["tool"]["flwr"]["app"]["config"])
        return cls.model_validate(config | {k.replace("_", "-"): v for k, v in overrides.items()})
