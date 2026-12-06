# Matplotlib's stubs leave many Axes/Figure methods partially unknown; checked per file, not per line.
# pyright: reportUnknownMemberType=false
"""The README figures, drawn from the data split and the results files.

Style: categorical hues in a fixed, colour-blind-validated order; each series keeps
its colour in every figure (FedAvg is always blue). Thin marks, white gaps between
stacked segments, recessive grid and axes, text in neutral inks rather than series colours.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import math
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fedmed import tables
from fedmed.data import (
    BLOOD_CELL_CLASSES,
    DATASET_LABELS,
    HOLDOUT_FRACTION,
    DatasetName,
    load,
    split_hospitals,
)
from fedmed.energy import describe_cpu_method
from fedmed.federation.settings import RunSettings
from fedmed.results import (
    SPLIT_LABELS,
    SPLITS,
    STRATEGY_LABELS,
    Precision,
    RunKind,
    RunResult,
    Split,
    cumulative_mb,
    mb_to_reach,
    read_all,
    select,
)

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#5f5f5f"
GRID = "#e6e6e6"
ESTIMATE = "#c9c9c9"
"""Neutral grey for estimated (not measured) quantities."""

COLOR = {
    "FedAvg": CATEGORICAL[0],
    "FedProx": CATEGORICAL[1],
    "Centralized": CATEGORICAL[2],
    "Local-only": CATEGORICAL[3],
    "FedAvg, DP": CATEGORICAL[4],
    "float16": CATEGORICAL[6],
}
"""One colour per series, the same in every figure."""


def hospital_name(hospital: int) -> str:
    return f"Hospital {chr(ord('A') + hospital)}"


def split_title(split: Split, alpha: float) -> str:
    return f"Non-IID (Dirichlet α = {alpha:g})" if split == "non-iid" else "IID (control)"  # noqa: RUF001


def _alpha(runs: list[RunResult]) -> float:
    """The Dirichlet alpha the Non-IID runs were split with."""
    return next(float(r.config["alpha"]) for r in runs if r.key.split == "non-iid")


def _save(fig: Figure, out: Path, name: str) -> Path:
    fig.tight_layout()
    path = tables.output_path(out, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "text.color": TEXT_PRIMARY,
        }
    )


def class_counts(dataset: DatasetName, num_hospitals: int, seed: int, alpha: float | None) -> np.ndarray:
    """Images per (Hospital, class) for a Hospital split, shape (num_hospitals, num_classes)."""
    labels = load(dataset, "train").labels.numpy()
    parts = split_hospitals(labels, num_hospitals, seed, alpha)
    num_classes = len(BLOOD_CELL_CLASSES)
    return np.stack([np.bincount(labels[p], minlength=num_classes) for p in parts])


def plot_hospital_split(out: Path, settings: RunSettings) -> Path:
    """Stacked bars: how many images of each class each Hospital holds, Non-IID vs IID."""
    _style()
    n = settings.num_hospitals
    panels = [
        (
            split_title("non-iid", settings.alpha),
            class_counts(settings.dataset, n, settings.split_seed, settings.alpha),
        ),
        (split_title("iid", settings.alpha), class_counts(settings.dataset, n, settings.split_seed, None)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    x = np.arange(n)
    for ax, (title, counts) in zip(axes, panels, strict=True):
        bottom = np.zeros(n)
        for cls, name in enumerate(BLOOD_CELL_CLASSES):
            ax.bar(
                x,
                counts[:, cls],
                bottom=bottom,
                width=0.6,
                color=CATEGORICAL[cls],
                edgecolor="white",
                linewidth=1.2,
                label=name,
            )
            bottom += counts[:, cls]
        for i, total in enumerate(bottom):
            ax.annotate(
                f"{int(total):,}",
                (i, total),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_SECONDARY,
                fontsize=8,
            )
        ax.set_xticks(x, [hospital_name(h) for h in range(n)])
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(f"Training images (before {HOLDOUT_FRACTION:.0%} hold-out)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), title="Blood-cell class"
    )
    fig.suptitle(
        f"How {DATASET_LABELS[settings.dataset]} is split across the {n} Hospitals",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    return _save(fig, out, "hospital-split.png")


def _baselines(runs: list[RunResult], split: Split) -> dict[RunKind, float]:
    """Mean final Global accuracy of each baseline present for `split`."""
    kinds: tuple[RunKind, ...] = ("centralized", "local-only")
    found: dict[RunKind, list[RunResult]] = {kind: select(runs, kind, split) for kind in kinds}
    return {kind: float(np.mean([r.final.global_accuracy for r in rs])) for kind, rs in found.items() if rs}


def _baseline_lines(ax: Axes, runs: list[RunResult], split: Split, centralized_at_left: bool = False) -> None:
    """Dashed reference lines for the baselines: Centralized labelled above its line, Local-only below.

    Labels sit at the right edge; `centralized_at_left` moves Centralized's to the left
    edge, for figures whose curve ends near it.
    """
    for kind, acc in _baselines(runs, split).items():
        ax.axhline(acc, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        above = kind == "centralized"
        left = above and centralized_at_left
        ax.annotate(
            f"{kind} ({acc:.2f})",
            (0 if left else 1, acc),
            xycoords=("axes fraction", "data"),
            xytext=(2 if left else -2, 3 if above else -3),
            textcoords="offset points",
            ha="left" if left else "right",
            va="bottom" if above else "top",
            color=TEXT_SECONDARY,
            fontsize=8,
        )


def plot_privacy_accuracy(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy against the Privacy budget (mean +/- std over seeds), Non-IID FedAvg."""
    by_epsilon: dict[float, list[float]] = {}
    for epsilon in {r.key.epsilon for r in runs}:
        chosen = select(runs, "federation", "non-iid", strategy="fedavg", epsilon=epsilon)
        if chosen:
            by_epsilon[epsilon] = [r.final.global_accuracy for r in chosen]
    finite = sorted(e for e in by_epsilon if math.isfinite(e))
    if not finite:
        return None

    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = [math.log2(e) for e in finite]
    means = [float(np.mean(by_epsilon[e])) for e in finite]
    stds = [float(np.std(by_epsilon[e])) for e in finite]
    color = COLOR["FedAvg"]
    ax.errorbar(xs, means, yerr=stds, color=color, linewidth=2, marker="o", markersize=6, capsize=3)
    ticks, labels = xs[:], [f"{e:g}" for e in finite]
    if math.inf in by_epsilon:
        x_inf = xs[-1] + 1.5
        acc_inf = by_epsilon[math.inf]
        mean_inf = float(np.mean(acc_inf))
        ax.errorbar(
            [x_inf],
            [mean_inf],
            yerr=[float(np.std(acc_inf))],
            color=color,
            marker="o",
            markersize=6,
            capsize=3,
            linewidth=0,
        )
        ax.plot([xs[-1], x_inf], [means[-1], mean_inf], color=color, linewidth=1.2, linestyle=":")
        ax.annotate(
            f"{mean_inf:.2f}",
            (x_inf, mean_inf),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=TEXT_SECONDARY,
            fontsize=8,
        )
        ticks.append(x_inf)
        labels.append("∞\n(no DP)")
    for x, m, sd in zip(xs, means, stds, strict=True):
        ax.annotate(
            f"{m:.2f}",
            (x, m - sd),
            xytext=(8, -6),
            textcoords="offset points",
            ha="left",
            va="top",
            color=TEXT_SECONDARY,
            fontsize=8,
        )
    # Centralized is labelled at the left; at the right the curve has already risen away from Local-only.
    _baseline_lines(ax, runs, "non-iid", centralized_at_left=True)
    ax.set_xticks(ticks, labels)
    ax.set_xlabel("Privacy budget ε per Hospital (δ = 1e-5)")
    ax.set_ylabel("Global accuracy after the final Round")
    ax.set_ylim(0.4, 1.0)
    seeds = max(len(v) for v in by_epsilon.values())
    ax.set_title(
        f"Privacy vs accuracy: Non-IID FedAvg, Patient-level DP ({seeds} seeds, mean ± std)", loc="left"
    )
    return _save(fig, out, "privacy-accuracy.png")


def plot_convergence(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy per Round, FedAvg vs FedProx, Non-IID and IID side by side (no DP)."""
    if not any(select(runs, "federation", sp, strategy=st) for sp in SPLITS for st in STRATEGY_LABELS):
        return None
    _style()
    alpha = _alpha(runs)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        for strategy, label in STRATEGY_LABELS.items():
            curves = [
                [r.global_accuracy for r in run.rounds]
                for run in select(runs, "federation", split, strategy=strategy)
            ]
            if not curves:
                continue
            mean = np.mean(np.array(curves), axis=0)
            ax.plot(
                np.arange(len(mean)),
                mean,
                color=COLOR[label],
                linewidth=2,
                label=f"{label} (final {mean[-1]:.2f})",
            )
        _baseline_lines(ax, runs, split)
        ax.set_title(split_title(split, alpha), loc="left")
        ax.set_xlabel("Round")
        ax.set_xlim(0, None)
        last_round = max(
            (r.final.round for r in select(runs, "federation", split, strategy="fedavg")), default=0
        )
        ax.set_xticks(range(0, last_round + 1, 5))
        ax.legend(loc="lower center")
    axes[0].set_ylabel("Global accuracy")
    axes[0].set_ylim(0.4, 1.0)
    mu = next(float(r.config["proximal-mu"]) for r in runs if r.key.strategy == "fedprox")
    fig.suptitle(f"Convergence without DP: FedAvg vs FedProx (μ = {mu:g})", x=0.02, ha="left", fontsize=11)
    return _save(fig, out, "convergence.png")


type Series = tuple[str, str, list[float]]
"""(legend label, colour key, one value per group)."""


def _grouped_bars(
    ax: Axes, groups: list[str], series: list[Series], ylabel: str, value_size: float = 7
) -> None:
    """Vertical grouped bars on a 0-1 scale with every value printed, legend above."""
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    for i, (label, color, vals) in enumerate(series):
        xs = x - 0.4 + width * (i + 0.5)
        ax.bar(xs, vals, width=width, color=COLOR[color], edgecolor="white", linewidth=1.5, label=label)
        for bar_x, value in zip(xs, vals, strict=True):
            if np.isnan(value):
                continue
            ax.annotate(
                f"{value:.2f}",
                (float(bar_x), value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_SECONDARY,
                fontsize=value_size,
                rotation=90 if value_size < 7 else 0,
            )
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.12)  # headroom for the labels on bars near 1
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), fontsize=8, borderaxespad=0.3)


def plot_class_accuracy(runs: list[RunResult], out: Path, split: Split = "non-iid") -> Path | None:
    """Recall per blood-cell class on the official test set: baselines vs FedAvg vs FedProx (no DP)."""
    local = select(runs, "local-only", split)
    hospitals = len({r.key.hospital for r in local})
    chosen: list[tuple[str, str, list[RunResult]]] = [
        (f"Local-only (mean of {hospitals} models)", "Local-only", local),
        ("Centralized", "Centralized", select(runs, "centralized", split)),
        ("FedAvg", "FedAvg", select(runs, "federation", split, strategy="fedavg")),
        ("FedProx", "FedProx", select(runs, "federation", split, strategy="fedprox")),
    ]
    num_classes = len(BLOOD_CELL_CLASSES)
    series: list[Series] = [
        (
            label,
            color,
            [
                float(np.mean([r.final.class_accuracy.get(str(c), np.nan) for r in rs]))
                for c in range(num_classes)
            ],
        )
        for label, color, rs in chosen
        if rs and rs[0].final.class_accuracy
    ]
    if len(series) < 2:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    classes = [name.replace(" ", "\n") for name in BLOOD_CELL_CLASSES]
    _grouped_bars(ax, classes, series, "Recall on the official test set", value_size=6.5)
    fig.suptitle(
        f"Per-class accuracy, {SPLIT_LABELS[split]}, no DP: monocytes held by one Hospital are averaged away",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    return _save(fig, out, "class-accuracy.png")


TARGET_ACCURACY: dict[Split, float] = {"non-iid": 0.80, "iid": 0.85}
"""Global accuracy at which "MB to reach the target" is read off, per split."""


def plot_communication(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy against cumulative Communication volume, FedAvg float32 vs float16 (no DP), seed 0."""
    precisions: list[tuple[Precision, str, str]] = [
        ("float32", "FedAvg", "float32 updates"),
        ("float16", "float16", "float16 updates (Update compression)"),
    ]
    if not any(select(runs, "federation", sp, strategy="fedavg", precision="float16") for sp in SPLITS):
        return None
    _style()
    alpha = _alpha(runs)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        target = TARGET_ACCURACY[split]
        ax.axhline(target, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        ax.annotate(
            f"target {target:.2f}",
            (0, target),
            xycoords=("axes fraction", "data"),
            xytext=(2, 3),
            textcoords="offset points",
            va="bottom",
            color=TEXT_SECONDARY,
            fontsize=8,
        )
        _baseline_lines(ax, runs, split)
        for precision, color, label in precisions:
            chosen = sorted(
                select(runs, "federation", split, strategy="fedavg", precision=precision),
                key=lambda r: r.key.seed,
            )
            if not chosen:
                continue
            run = chosen[0]
            sent = cumulative_mb(run)
            accuracy = [r.global_accuracy for r in run.rounds]
            reached = mb_to_reach(run, target)
            suffix = f", target at {reached:.0f} MB" if reached is not None else ""
            ax.plot(sent, accuracy, color=COLOR[color], linewidth=2, label=f"{label}{suffix}")
            if reached is not None:
                ax.plot(
                    [reached],
                    [accuracy[sent.index(reached)]],
                    marker="o",
                    markersize=7,
                    color=COLOR[color],
                    markeredgecolor="white",
                    markeredgewidth=2,
                    zorder=3,
                )
        ax.set_title(split_title(split, alpha), loc="left")
        ax.set_xlabel("Cumulative MB sent (Downlink + Uplink)")
        ax.set_xlim(0, None)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), fontsize=8)
    axes[0].set_ylabel("Global accuracy")
    axes[0].set_ylim(0.4, 1.0)
    fig.suptitle(
        "Communication volume, FedAvg without DP, seed 0: float16 updates halve the Uplink",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    return _save(fig, out, "communication.png")


def plot_energy(runs: list[RunResult], out: Path) -> Path | None:
    """Energy per configuration (Non-IID): measured CPU energy plus estimated RAM energy."""
    rows = tables.energy_by_configuration(runs)
    if not rows:
        return None
    measured = [r for r in runs if r.energy]
    methods = sorted({describe_cpu_method(r.energy.cpu_method) for r in measured if r.energy})
    cpu_method = "; ".join(methods)
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    cpu = np.array([r[1] for r in rows]) * 1000
    ram = np.array([r[2] for r in rows]) * 1000
    ax.barh(
        y,
        cpu,
        height=0.6,
        color=CATEGORICAL[0],
        edgecolor="white",
        linewidth=2,
        label=f"CPU ({cpu_method})",
    )
    ax.barh(
        y,
        ram,
        left=cpu,
        height=0.6,
        color=ESTIMATE,
        edgecolor="white",
        linewidth=2,
        label="RAM (estimated by CodeCarbon)",
    )
    for yi, c, r in zip(y, cpu, ram, strict=True):
        ax.annotate(
            f"{c + r:.2f} Wh",
            (c + r, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_SECONDARY,
            fontsize=8,
        )
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel(f"Energy per run (Wh), Non-IID split, {tables.rounds_label(measured)} or epochs")
    ax.set_xlim(0, float((cpu + ram).max()) * 1.15)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, borderaxespad=0.3)
    fig.suptitle(
        "Energy per run: DP-SGD costs more compute, float16 updates cost none", x=0.02, ha="left", fontsize=11
    )
    return _save(fig, out, "energy.png")


def plot_hospital_accuracy(runs: list[RunResult], out: Path) -> Path | None:
    """Hospital accuracy (each Hospital's own held-out images), Non-IID, mean over seeds."""
    series: list[Series] = []
    local = select(runs, "local-only")
    if local:
        own: dict[int, list[float]] = defaultdict(list)
        for r in local:
            h = r.key.hospital
            assert h is not None
            own[h].append(r.final.hospital_accuracy[str(h)])
        series.append(("Local-only (own model)", "Local-only", [float(np.mean(own[h])) for h in sorted(own)]))
    for label, color, chosen in (
        ("Centralized", "Centralized", select(runs, "centralized")),
        ("FedAvg, no DP", "FedAvg", select(runs, "federation", strategy="fedavg")),
        ("FedAvg, DP ε = 4", "FedAvg, DP", select(runs, "federation", strategy="fedavg", epsilon=4.0)),
    ):
        if chosen:
            hospitals = sorted(chosen[0].final.hospital_accuracy, key=int)
            means = [float(np.mean([r.final.hospital_accuracy[h] for r in chosen])) for h in hospitals]
            series.append((label, color, means))
    if len(series) < 2:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    hospitals = [hospital_name(h) for h in range(len(series[0][2]))]
    _grouped_bars(ax, hospitals, series, "Hospital accuracy (own held-out images)")
    fig.suptitle(
        "Per-Hospital accuracy, Non-IID: who gains from joining the Federation",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    return _save(fig, out, "hospital-accuracy.png")


def plot_all(runs_dir: Path, out: Path, settings: RunSettings) -> list[Path]:
    """Regenerate every figure and table: the split from the data, the rest from the results files."""
    runs = read_all(runs_dir) if runs_dir.exists() else []
    paths = [plot_hospital_split(out, settings)]
    if runs:
        optional = (
            plot_convergence(runs, out),
            plot_class_accuracy(runs, out),
            plot_communication(runs, out),
            plot_privacy_accuracy(runs, out),
            plot_energy(runs, out),
            plot_hospital_accuracy(runs, out),
            tables.write_energy_table(runs, out),
            tables.write_summary_table(runs, out),
        )
        paths += [p for p in optional if p is not None]
    return paths
