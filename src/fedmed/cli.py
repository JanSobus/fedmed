"""Command-line entry points: `fedmed baselines`, `fedmed sweep` and `fedmed plots`."""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import torch

from fedmed import baselines, plots, results, sweep
from fedmed.federation.settings import RunSettings


def _run_baselines(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    runs_dir: Path = args.runs_dir
    for split in args.splits:
        for seed in args.seeds:
            settings = RunSettings.from_pyproject(args.config, split=split, seed=seed)
            jobs: list[tuple[str, Callable[[], results.RunResult]]] = [
                (
                    results.run_name(baselines.centralized_config(settings)),
                    lambda s=settings: baselines.centralized(s),
                )
            ]
            for h in range(settings.num_hospitals):
                name = results.run_name(baselines.local_only_config(settings, h))
                jobs.append((name, lambda s=settings, h=h: baselines.local_only(s, h)))
            for name, job in jobs:
                path = runs_dir / f"{name}.json"
                if path.exists() and not args.force:
                    print(f"skip  {name} (results file exists)")
                    continue
                start = time.monotonic()
                run = job()
                results.write(run, path)
                accuracy = run.rounds[-1].global_accuracy
                print(f"done  {name}: Global accuracy {accuracy:.3f} ({time.monotonic() - start:.0f} s)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fedmed", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    b = commands.add_parser("baselines", help="train the Centralized and Local-only baselines")
    b.add_argument("--splits", nargs="+", default=["non-iid", "iid"], choices=["non-iid", "iid"])
    b.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    b.add_argument("--runs-dir", type=Path, default=Path("runs"))
    b.add_argument(
        "--config", type=Path, default=Path("pyproject.toml"), help="where [tool.flwr.app.config] lives"
    )
    b.add_argument("--threads", type=int, default=torch.get_num_threads())
    b.add_argument("--force", action="store_true", help="retrain even if the results file exists")

    s = commands.add_parser("sweep", help="run every Federation configuration x seed with `flwr run`")
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument(
        "--config", type=Path, default=Path("pyproject.toml"), help="the Flower app's pyproject.toml"
    )
    s.add_argument("--force", action="store_true", help="rerun even if the results file exists")

    p = commands.add_parser("plots", help="regenerate the README figures from the results files")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))

    args = parser.parse_args(argv)
    if args.command == "baselines":
        _run_baselines(args)
    elif args.command == "sweep":
        sweep.run(args.config, args.seeds, args.force)
    elif args.command == "plots":
        for path in plots.plot_all(args.runs_dir, args.out):
            print(f"Wrote {path}")
