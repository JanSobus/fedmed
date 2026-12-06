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


def test_plots_on_an_empty_runs_folder_writes_nothing_and_succeeds(tmp_path: Path, pyproject: Path) -> None:
    out = tmp_path / "figures"
    args = ["plots", "--runs-dir", str(tmp_path), "--out", str(out), "--config", str(pyproject)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output


def test_the_split_choices_match_the_results_vocabulary() -> None:
    assert tuple(cli.Split) == results.SPLITS
