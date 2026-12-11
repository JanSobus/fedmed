"""Command-line entry points: `fedmed baselines`, `sweep`, `plots`, `certs` and `deploy`."""

import logging
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import torch
import typer
from typer.models import OptionInfo

from fedmed import baselines, logs, plots, results, sweep
from fedmed.federation import certs, deploy
from fedmed.federation.deploy import Ports
from fedmed.federation.launch import Overrides, parse_run_config
from fedmed.federation.settings import RunSettings

logger = logging.getLogger(__name__)

app = typer.Typer(help=__doc__, no_args_is_help=True, add_completion=False)


class Split(StrEnum):
    """`results.Split` as an enum: Typer can't take a Literal for a repeatable option."""

    NON_IID = "non-iid"
    IID = "iid"


def option(
    *param_decls: str, help: str, default: Callable[[], object] | None = None, shown: str = ""
) -> OptionInfo:
    """`typer.Option`, typed: its overloads mention click's partly untyped ParamType.

    `default` is a factory, so no parameter needs a call or a mutable value as its
    default; `shown` is what the help prints for it.
    """
    info: OptionInfo = typer.Option(  # pyright: ignore[reportUnknownMemberType]
        *param_decls, help=help, default_factory=default, show_default=shown or True
    )
    return info


Seeds = Annotated[
    list[int],
    option("--seed", help="training seed; repeat for several", default=lambda: [0, 1, 2], shown="0 1 2"),
]
Force = Annotated[bool, option(help="redo runs whose results file already exists")]
RunsDir = Annotated[
    Path, option(help="folder of the results files", default=lambda: Path("runs"), shown="runs")
]
Config = Annotated[
    Path,
    option(
        help=r"the pyproject.toml whose \[tool.flwr.app.config] holds the run settings",
        default=lambda: Path("pyproject.toml"),
        shown="pyproject.toml",
    ),
]


@app.callback()
def _setup() -> None:
    logs.configure()


@app.command("baselines")
def run_baselines(
    *,
    split: Annotated[
        list[Split],
        option(
            help="Hospital split; repeat for several",
            default=lambda: [Split.NON_IID, Split.IID],
            shown="non-iid iid",
        ),
    ],
    seed: Seeds,
    runs_dir: RunsDir,
    config: Config,
    threads: Annotated[
        int, option(help="PyTorch CPU threads", default=torch.get_num_threads, shown="all cores")
    ],
    force: Force = False,
) -> None:
    """Train the Centralized and Local-only baselines."""
    torch.set_num_threads(threads)
    for one_split in split:
        for one_seed in seed:
            settings = RunSettings.from_pyproject(
                config, split=one_split.value, seed=one_seed, runs_dir=str(runs_dir)
            )
            jobs: list[tuple[Path, Callable[[], results.RunResult]]] = [
                (settings.results_path("centralized"), lambda s=settings: baselines.centralized(s))
            ]
            for h in range(settings.num_hospitals):
                jobs.append(
                    (
                        settings.results_path("local-only", h),
                        lambda s=settings, h=h: baselines.local_only(s, h),
                    )
                )
            for path, job in jobs:
                if path.exists() and not force:
                    logger.info("skip %s (results file exists)", path.stem)
                    continue
                start = time.monotonic()
                run = job()
                results.write(run, path)
                accuracy = run.final.global_accuracy
                logger.info(
                    "done %s: Global accuracy %.3f (%.0f s)", path.stem, accuracy, time.monotonic() - start
                )


@app.command("sweep")
def run_sweep(*, seed: Seeds, config: Config, force: Force = False) -> None:
    """Run every Federation configuration x seed with `flwr run`."""
    sweep.run(config, seed, force)


@app.command("plots")
def run_plots(
    *,
    runs_dir: RunsDir,
    out: Annotated[
        Path,
        option(
            help="folder for the figures and tables",
            default=lambda: Path("docs/figures"),
            shown="docs/figures",
        ),
    ],
    config: Config,
) -> None:
    """Regenerate the README figures and tables from the results files."""
    settings = RunSettings.from_pyproject(config)
    for path in plots.plot_all(runs_dir, out, settings):
        logger.info("wrote %s", path)


CertsFolder = Annotated[
    Path,
    option(
        "--certs",
        help="folder of the CA, Server certificate and Hospital keys",
        default=lambda: Path("certs"),
        shown="certs",
    ),
]


@app.command("certs")
def run_certs(
    *,
    folder: CertsFolder,
    config: Config,
    force: Annotated[bool, option(help="replace existing certificates and keys")] = False,
) -> None:
    """Create the TLS certificates and one Hospital key per Hospital for `fedmed deploy`."""
    settings = RunSettings.from_pyproject(config)
    created = certs.create(folder, settings.num_hospitals, force)
    logger.info("credentials for %d Hospitals in %s", settings.num_hospitals, created.folder)


@app.command("deploy")
def run_deploy(
    *,
    epsilon: Annotated[
        float, option(help="Privacy budget per Hospital; inf turns DP off", default=lambda: 4.0, shown="4")
    ],
    split: Annotated[Split, option(help="Hospital split", default=lambda: Split.NON_IID, shown="non-iid")],
    seed: Annotated[int, option(help="training seed", default=lambda: 0, shown="0")],
    num_rounds: Annotated[
        int | None, option(help="Rounds (default: the run settings)", default=lambda: None, shown="20")
    ],
    run_config: Annotated[
        str,
        option(
            help="any other run setting, as for `flwr run`, e.g. 'strategy=\"fedprox\" epsilon=inf'",
            default=lambda: "",
            shown="none",
        ),
    ],
    port: Annotated[int, option(help="the Server's port", default=lambda: Ports().server, shown="9443")],
    runs_dir: Annotated[
        Path,
        option(help="folder of the results file", default=lambda: Path("runs-deploy"), shown="runs-deploy"),
    ],
    folder: CertsFolder,
    work: Annotated[
        Path,
        option(
            help="the Deployment's Flower settings and process logs",
            default=lambda: Path(".deploy"),
            shown=".deploy",
        ),
    ],
    config: Config,
) -> None:
    """Run one Federation as a Deployment: separate processes, TLS, authenticated Hospitals.

    Certificates and Hospital keys are created on first use.
    """
    overrides: Overrides = {
        "split": split.value,
        "epsilon": epsilon,
        "seed": seed,
        "runs-dir": runs_dir.as_posix(),
    }
    if num_rounds is not None:
        overrides["num-rounds"] = num_rounds
    overrides |= parse_run_config(run_config)
    settings = RunSettings.from_pyproject(config, **overrides)  # a bad setting fails here, before any process
    credentials = certs.create(folder, settings.num_hospitals)
    start = time.monotonic()
    path = deploy.run(config.parent, credentials, overrides, work, ports=Ports(server=port))
    logger.info("wrote %s (%.0f s); process logs in %s", path, time.monotonic() - start, work / "logs")


def main() -> None:
    app()
