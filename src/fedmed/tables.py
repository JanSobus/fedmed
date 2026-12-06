"""The README's markdown tables, generated from the results files: the summary and the energy/CO2 table."""

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fedmed.data import BLOOD_CELL_CLASSES, DATASET_LABELS
from fedmed.energy import COUNTRIES, carbon_intensity
from fedmed.results import SPLIT_LABELS, SPLITS, RunResult, Split, cumulative_mb, select


@dataclass(frozen=True)
class Row:
    """One configuration in a table: its label and the runs it averages over."""

    label: str
    split: Split
    runs: list[RunResult]
    energy_groups: list[list[RunResult]]
    """Runs whose energy adds up to one row value: one run each, or a seed's four Local-only runs."""


def _per_seed(runs: list[RunResult]) -> list[list[RunResult]]:
    by_seed: dict[int, list[RunResult]] = defaultdict(list)
    for r in runs:
        by_seed[r.key.seed].append(r)
    return list(by_seed.values())


def rows(runs: list[RunResult], splits: tuple[Split, ...] = SPLITS) -> list[Row]:
    """Every configuration of the experiment, in README order, skipping those with no runs."""
    mu = next((float(r.config["proximal-mu"]) for r in runs if r.key.strategy == "fedprox"), math.nan)
    found: list[Row] = []

    def add(
        label: str, split: Split, chosen: list[RunResult], groups: list[list[RunResult]] | None = None
    ) -> None:
        if chosen:
            found.append(Row(label, split, chosen, groups if groups is not None else [[r] for r in chosen]))

    for split in splits:
        add("Centralized", split, select(runs, "centralized", split))
        local = select(runs, "local-only", split)
        add("Local-only", split, local, _per_seed(local))
        add("FedAvg", split, select(runs, "federation", split, strategy="fedavg"))
        add(f"FedProx (μ = {mu:g})", split, select(runs, "federation", split, strategy="fedprox"))
        add(
            "FedAvg, float16 updates",
            split,
            select(runs, "federation", split, strategy="fedavg", precision="float16"),
        )
    epsilons = sorted({r.key.epsilon for r in runs if math.isfinite(r.key.epsilon)}, reverse=True)
    for epsilon in epsilons:
        add(
            f"FedAvg, DP ε = {epsilon:g}",
            "non-iid",
            select(runs, "federation", "non-iid", strategy="fedavg", epsilon=epsilon),
        )
    return found


def _wh(row: Row) -> list[float]:
    """Energy per row value in Wh; groups with any run lacking energy data are skipped."""
    return [
        sum(r.energy.total_kwh for r in g if r.energy) * 1000
        for g in row.energy_groups
        if all(r.energy for r in g)
    ]


def energy_by_configuration(runs: list[RunResult]) -> list[tuple[str, float, float]]:
    """(label, CPU kWh, RAM kWh) per configuration on the Non-IID split, mean over seeds.

    Local-only adds up its Hospitals' runs, so every row is the energy of training on
    the whole Federation's data once. Configurations without energy data are skipped.
    """
    table: list[tuple[str, float, float]] = []
    for row in rows(runs, splits=("non-iid",)):
        groups = [g for g in row.energy_groups if all(r.energy for r in g)]
        if not groups:
            continue
        cpu = float(np.mean([sum(r.energy.cpu_kwh for r in g if r.energy) for g in groups]))
        ram = float(np.mean([sum(r.energy.ram_kwh for r in g if r.energy) for g in groups]))
        label = f"Local-only ({len(groups[0])} Hospitals)" if row.label == "Local-only" else row.label
        table.append((label, cpu, ram))
    return table


def write_energy_table(runs: list[RunResult], out: Path) -> Path | None:
    """Markdown table for the README: Wh per configuration and the CO2 it would emit on each grid."""
    table = energy_by_configuration(runs)
    if not table:
        return None
    intensity = carbon_intensity()
    header = (
        "| Configuration | Energy (Wh) | " + " | ".join(f"g CO2-eq, {n}" for n in COUNTRIES.values()) + " |"
    )
    lines = [header, "|" + "---|" * (2 + len(COUNTRIES))]
    for label, cpu_kwh, ram_kwh in table:
        kwh = cpu_kwh + ram_kwh
        cells = " | ".join(f"{kwh * intensity[code]:.2f}" for code in COUNTRIES)
        lines.append(f"| {label} | {kwh * 1000:.2f} | {cells} |")
    lines.append("")
    lines.append(
        "Grid intensities (g CO2-eq/kWh, CodeCarbon's country table): "
        + ", ".join(f"{name} {intensity[code]:.0f}" for code, name in COUNTRIES.items())
        + "."
    )
    return _write(out, "energy-co2.md", lines)


def _mean_sd(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if values else "n/a"


def rounds_label(runs: list[RunResult]) -> str:
    """How long the runs trained, e.g. "20 Rounds" (a baseline's epochs count as Rounds)."""
    counts = sorted({r.final.round for r in runs})
    return f"{'/'.join(map(str, counts))} Rounds"


def dataset_label(runs: list[RunResult]) -> str:
    names = sorted({DATASET_LABELS.get(str(r.config["dataset"]), str(r.config["dataset"])) for r in runs})
    return " and ".join(names)


def _footnote(runs: list[RunResult]) -> str:
    return (
        f"Global accuracy and monocyte recall on the official {dataset_label(runs)} test set after"
        f" {rounds_label(runs)} (or epochs). MB: Downlink + Uplink payload, all Hospitals, all Rounds."
        " Wh: CPU (measured) + RAM (estimated) per run."
    )


def write_summary_table(runs: list[RunResult], out: Path) -> Path | None:
    """Markdown summary for the README: one row per configuration, means over seeds."""
    monocyte = str(BLOOD_CELL_CLASSES.index("monocyte"))
    lines = [
        "| Configuration | Split | Global accuracy | Monocyte recall | MB sent | Wh |",
        "|---|---|---|---|---|---|",
    ]
    found = rows(runs)
    if not found:
        return None
    for row in found:
        accuracy = _mean_sd([r.final.global_accuracy for r in row.runs])
        mono = f"{np.mean([r.final.class_accuracy.get(monocyte, np.nan) for r in row.runs]):.2f}"
        sent = [cumulative_mb(r)[-1] for r in row.runs if any(rec.uplink_bytes for rec in r.rounds)]
        mb = f"{np.mean(sent):.1f}" if sent else "n/a"
        wh_values = _wh(row)
        wh = f"{np.mean(wh_values):.2f}" if wh_values else "n/a"
        n = len(row.energy_groups[0])
        label = (
            f"Local-only ({n} Hospitals' own models; Wh for all {n})"
            if row.label == "Local-only"
            else row.label
        )
        lines.append(f"| {label} | {SPLIT_LABELS[row.split]} | {accuracy} | {mono} | {mb} | {wh} |")
    seeds = sorted({r.key.seed for r in runs})
    lines += [
        "",
        f"Mean ± standard deviation over seeds {', '.join(map(str, seeds))};"
        + " for Local-only, over all its models (every Hospital, every seed). "
        + _footnote(runs),
    ]
    return _write(out, "summary.md", lines)


def output_path(out: Path, name: str) -> Path:
    """Where a generated figure or table goes, creating the folder if needed."""
    out.mkdir(parents=True, exist_ok=True)
    return out / name


def _write(out: Path, name: str, lines: list[str]) -> Path:
    path = output_path(out, name)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
