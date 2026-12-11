from pathlib import Path

import pytest
from typer.testing import CliRunner

from fedmed import cli, results, sweep
from fedmed.federation import certs, deploy

runner = CliRunner()

type SweepCall = tuple[Path, list[int], bool]


@pytest.fixture
def sweep_calls(monkeypatch: pytest.MonkeyPatch) -> list[SweepCall]:
    """Replaces the sweep with a recorder of the arguments the CLI passes it."""
    calls: list[SweepCall] = []

    def record(pyproject: Path, seeds: list[int], force: bool) -> None:
        calls.append((pyproject, seeds, force))

    monkeypatch.setattr(sweep, "run", record)
    return calls


def test_help_lists_every_command() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("baselines", "sweep", "plots", "certs", "deploy"):
        assert command in result.output


def test_repeated_options_reach_the_sweep_typed(sweep_calls: list[SweepCall], pyproject: Path) -> None:
    result = runner.invoke(
        cli.app, ["sweep", "--seed", "1", "--seed", "2", "--config", str(pyproject), "--force"]
    )
    assert result.exit_code == 0, result.output
    assert sweep_calls == [(pyproject, [1, 2], True)]


def test_defaults_come_from_their_factories(sweep_calls: list[SweepCall]) -> None:
    assert runner.invoke(cli.app, ["sweep"]).exit_code == 0
    assert sweep_calls == [(Path("pyproject.toml"), [0, 1, 2], False)]


def test_an_unknown_split_is_rejected() -> None:
    result = runner.invoke(cli.app, ["baselines", "--split", "noniid"])
    assert result.exit_code != 0


def test_plots_on_an_empty_runs_folder_draws_only_the_split(tmp_path: Path, pyproject: Path) -> None:
    # The split figure comes from the data: use the synthetic dataset, so no download is needed.
    config = tmp_path / "pyproject.toml"
    default = 'dataset = "bloodmnist"'
    text = pyproject.read_text(encoding="utf-8")
    assert default in text
    config.write_text(text.replace(default, 'dataset = "synthetic"'), encoding="utf-8")
    runs, out = tmp_path / "runs", tmp_path / "figures"
    runs.mkdir()

    args = ["plots", "--runs-dir", str(runs), "--out", str(out), "--config", str(config)]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    assert [p.name for p in out.iterdir()] == ["hospital-split.png"]


def test_certs_creates_one_key_per_hospital_in_the_run_settings(tmp_path: Path, pyproject: Path) -> None:
    folder = tmp_path / "certs"
    result = runner.invoke(cli.app, ["certs", "--certs", str(folder), "--config", str(pyproject)])

    assert result.exit_code == 0, result.output
    names = sorted(p.name for p in folder.iterdir())
    hospitals = [f"hospital-{h}{ext}" for h in "abcd" for ext in ("", ".pub")]
    assert names == sorted(["ca.crt", "server.crt", "server.key", *hospitals])


type DeployCall = tuple[Path, Path, dict[str, str | float], Path, int]


@pytest.fixture
def deploy_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[DeployCall]:
    """Replaces the Deployment with a recorder of what the CLI asks it to run."""
    calls: list[DeployCall] = []

    def record(
        project: Path,
        credentials: certs.Credentials,
        overrides: dict[str, str | float],
        work: Path,
        *,
        ports: deploy.Ports,
    ) -> Path:
        calls.append((project, credentials.folder, overrides, work, ports.server))
        return tmp_path / "result.json"

    monkeypatch.setattr(deploy, "run", record)
    monkeypatch.chdir(tmp_path)  # credentials are created in the working folder
    return calls


def test_deploy_defaults_to_epsilon_4_seed_0_with_credentials_created(
    deploy_calls: list[DeployCall], pyproject: Path, tmp_path: Path
) -> None:
    result = runner.invoke(cli.app, ["deploy", "--config", str(pyproject)])

    assert result.exit_code == 0, result.output
    expected = {
        "split": "non-iid",
        "epsilon": 4.0,
        "seed": 0,
        "runs-dir": "runs-deploy",
    }
    default_port = deploy.Ports().server
    assert deploy_calls == [(pyproject.parent, Path("certs"), expected, Path(".deploy"), default_port)]
    assert (tmp_path / "certs" / "hospital-d").exists()  # one key per Hospital in the run settings


def test_deploy_options_reach_the_run(deploy_calls: list[DeployCall], pyproject: Path) -> None:
    args = ["deploy", "--config", str(pyproject), "--epsilon", "inf", "--split", "iid", "--seed", "2"]
    result = runner.invoke(cli.app, [*args, "--num-rounds", "3"])

    assert result.exit_code == 0, result.output
    overrides = deploy_calls[0][2]
    assert overrides["epsilon"] == float("inf")
    assert (overrides["split"], overrides["seed"], overrides["num-rounds"]) == ("iid", 2, 3)


def test_the_split_choices_match_the_results_vocabulary() -> None:
    assert tuple(cli.Split) == results.SPLITS


def test_deploy_takes_any_run_config_override_and_a_server_port(
    deploy_calls: list[DeployCall], pyproject: Path
) -> None:
    run_config = 'strategy="fedprox" epsilon=inf precision="float16" num-hospitals=3'
    args = ["deploy", "--config", str(pyproject), "--run-config", run_config, "--port", "9555"]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    _, _, overrides, _, port = deploy_calls[0]
    assert overrides["strategy"] == "fedprox"
    assert overrides["epsilon"] == float("inf")
    assert (overrides["precision"], overrides["num-hospitals"]) == ("float16", 3)
    assert port == 9555
