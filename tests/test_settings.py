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


def test_fedprox_with_dp_is_rejected() -> None:
    with pytest.raises(ValidationError, match="FedProx"):
        RunSettings.model_validate(_defaults() | {"strategy": "fedprox", "epsilon": 4.0})
    assert RunSettings.model_validate(_defaults() | {"strategy": "fedprox"}).strategy == "fedprox"


def test_dp_is_off_by_default_and_on_for_a_finite_epsilon() -> None:
    assert not RunSettings.model_validate(_defaults()).dp_enabled
    assert RunSettings.model_validate(_defaults() | {"epsilon": 4.0}).dp_enabled


@pytest.mark.parametrize(
    "override",
    [
        {"epsilon": 0.0},
        {"split": "noniid"},
        {"alpha": 0.0},
        {"momentum": 1.0},
        {"num-hospitals": 1},
        {"num-rouds": 20},
    ],
)
def test_invalid_or_misspelled_settings_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunSettings.model_validate(_defaults() | override)


def test_federation_results_file_name_matches_the_documented_scheme() -> None:
    settings = RunSettings.from_pyproject(PYPROJECT, split="non-iid", strategy="fedprox", seed=1)
    assert (
        settings.results_path("federation").name
        == "federation-bloodmnist-non-iid-fedprox-mu0.01-epsinf-seed1.json"
    )


def test_federation_results_config_records_every_setting_but_the_output_folder() -> None:
    settings = RunSettings.from_pyproject(PYPROJECT)
    config = settings.results_config("federation")
    assert config["kind"] == "federation"
    assert "runs-dir" not in config
    assert set(config) - {"kind"} == set(settings.model_dump(by_alias=True)) - {"runs-dir"}
