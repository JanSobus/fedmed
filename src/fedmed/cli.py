"""Command-line entry points: `fedmed plots` (more commands arrive with later tickets)."""

import argparse
from pathlib import Path

from fedmed import plots


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fedmed", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("plots", help="regenerate the README figures from the results files")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))

    args = parser.parse_args(argv)
    if args.command == "plots":
        for path in plots.plot_all(args.runs_dir, args.out):
            print(f"Wrote {path}")
