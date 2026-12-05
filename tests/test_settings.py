import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from fedmed.federation.settings import RunSettings

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _defaults() -> dict[str, object]:
    with PYPROJECT.open("rb") as f:
        return dict(tomllib.load(f)["tool"]["flwr"]["app"]["config"])


def test_the_run_config_in_pyproject_is_valid() -> None:
    settings = RunSettings.model_validate(_defaults())
    assert settings.num_hospitals == 4


def test_split_alpha_is_used_only_for_the_non_iid_split() -> None:
    assert RunSettings.model_validate(_defaults() | {"split": "non-iid", "alpha": 0.5}).split_alpha == 0.5
    assert RunSettings.model_validate(_defaults() | {"split": "iid"}).split_alpha is None


@pytest.mark.parametrize(
    "override",
    [{"split": "noniid"}, {"alpha": 0.0}, {"momentum": 1.0}, {"num-hospitals": 1}, {"num-rouds": 20}],
)
def test_invalid_or_misspelled_settings_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunSettings.model_validate(_defaults() | override)
