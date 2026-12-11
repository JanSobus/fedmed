from pathlib import Path

import pytest
from typer.testing import CliRunner

from fedmed import cli, results, sweep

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


def test_help_lists_the_three_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("baselines", "sweep", "plots"):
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
    result = runner.invoke(cli.app, ["certs", "--folder", str(folder), "--config", str(pyproject)])

    assert result.exit_code == 0, result.output
    names = sorted(p.name for p in folder.iterdir())
    hospitals = [f"hospital-{h}{ext}" for h in "abcd" for ext in ("", ".pub")]
    assert names == sorted(["ca.crt", "server.crt", "server.key", *hospitals])


def test_the_split_choices_match_the_results_vocabulary() -> None:
    assert tuple(cli.Split) == results.SPLITS
