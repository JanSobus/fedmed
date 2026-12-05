# Matplotlib's stubs leave many Axes/Figure methods partially unknown; checked per file, not per line.
# pyright: reportUnknownMemberType=false
"""The README figures, drawn from the data split and the results files.

Style: categorical hues in a fixed, colour-blind-validated order (one per class,
never cycled), thin bars with a white gap between stacked segments, recessive
grid and axes, text in neutral inks rather than series colours.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import math
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from fedmed.data import DatasetName, load, split_hospitals
from fedmed.energy import COUNTRIES, carbon_intensity
from fedmed.results import RunResult, cumulative_mb, mb_to_reach, read_all

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#5f5f5f"
GRID = "#e6e6e6"

BLOOD_CELL_CLASSES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]


def hospital_name(hospital: int) -> str:
    return f"Hospital {chr(ord('A') + hospital)}"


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


def plot_hospital_split(out: Path, num_hospitals: int = 4, seed: int = 0, alpha: float = 0.5) -> Path:
    """Stacked bars: how many images of each class each Hospital holds, Non-IID vs IID."""
    _style()
    panels = [
        (f"Non-IID (Dirichlet α = {alpha})", class_counts("bloodmnist", num_hospitals, seed, alpha)),  # noqa: RUF001
        ("IID (control)", class_counts("bloodmnist", num_hospitals, seed, None)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    x = np.arange(num_hospitals)
    for ax, (title, counts) in zip(axes, panels, strict=True):
        bottom = np.zeros(num_hospitals)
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
        ax.set_xticks(x, [hospital_name(h) for h in range(num_hospitals)])
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Training images (before 20% hold-out)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), title="Blood-cell class"
    )
    fig.suptitle("How BloodMNIST is split across the four Hospitals", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hospital-split.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def final_accuracy(run: RunResult) -> float:
    return run.rounds[-1].global_accuracy


def _is_main_federation(run: RunResult, split: str = "non-iid") -> bool:
    c = run.config
    return (
        c.get("kind") == "federation"
        and c.get("split") == split
        and c.get("strategy") == "fedavg"
        and c.get("precision", "float32") == "float32"
    )


def _baselines(runs: list[RunResult], split: str) -> dict[str, float]:
    """Mean final Global accuracy of each baseline kind present for `split`."""
    found: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        kind = str(run.config.get("kind"))
        if kind in ("centralized", "local-only") and run.config.get("split") == split:
            found[kind].append(final_accuracy(run))
    return {kind: float(np.mean(accs)) for kind, accs in found.items()}


def plot_privacy_accuracy(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy against the Privacy budget (mean +/- std over seeds), Non-IID FedAvg."""
    by_epsilon: dict[float, list[float]] = defaultdict(list)
    for run in runs:
        if _is_main_federation(run):
            by_epsilon[float(run.config.get("epsilon", math.inf))].append(final_accuracy(run))
    finite = sorted(e for e in by_epsilon if math.isfinite(e))
    if not finite:
        return None

    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = [math.log2(e) for e in finite]
    means = [float(np.mean(by_epsilon[e])) for e in finite]
    stds = [float(np.std(by_epsilon[e])) for e in finite]
    color = CATEGORICAL[0]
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
    # Centralized (upper bound) is labelled above its line at the left; Local-only (lower
    # bound) below its line at the right, where the curve has already risen away from it.
    label_at = {"centralized": (ticks[0], 3, "left", "bottom"), "local-only": (ticks[-1], -3, "right", "top")}
    for kind, acc in _baselines(runs, "non-iid").items():
        ax.axhline(acc, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        x, dy, ha, va = label_at[kind]
        ax.annotate(
            f"{kind} baseline ({acc:.2f})",
            (x, acc),
            xytext=(0, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=TEXT_SECONDARY,
            fontsize=8,
        )
    ax.set_xticks(ticks, labels)
    ax.set_xlabel("Privacy budget ε per Hospital (δ = 1e-5)")
    ax.set_ylabel("Global accuracy after the final Round")
    ax.set_ylim(0.4, 1.0)
    seeds = max(len(v) for v in by_epsilon.values())
    ax.set_title(
        f"Privacy vs accuracy: Non-IID FedAvg, Patient-level DP ({seeds} seeds, mean ± std)", loc="left"
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "privacy-accuracy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _no_dp_federation(run: RunResult, split: str, strategy: str) -> bool:
    c = run.config
    return (
        c.get("kind") == "federation"
        and c.get("split") == split
        and c.get("strategy") == strategy
        and not math.isfinite(float(c.get("epsilon", math.inf)))
        and c.get("precision", "float32") == "float32"
    )


STRATEGY_LABELS = {"fedavg": "FedAvg", "fedprox": "FedProx"}


def plot_convergence(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy per Round, FedAvg vs FedProx, Non-IID and IID side by side (no DP)."""
    splits = [("non-iid", "Non-IID (Dirichlet α = 0.5)"), ("iid", "IID (control)")]  # noqa: RUF001
    if not any(_no_dp_federation(r, sp, st) for r in runs for sp, _ in splits for st in STRATEGY_LABELS):
        return None
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (split, title) in zip(axes, splits, strict=True):
        for slot, (strategy, label) in enumerate(STRATEGY_LABELS.items()):
            curves = [
                [r.global_accuracy for r in run.rounds]
                for run in runs
                if _no_dp_federation(run, split, strategy)
            ]
            if not curves:
                continue
            mean = np.mean(np.array(curves), axis=0)
            ax.plot(
                np.arange(len(mean)),
                mean,
                color=CATEGORICAL[slot],
                linewidth=2,
                label=f"{label} (final {mean[-1]:.2f})",
            )
        for kind, acc in _baselines(runs, split).items():
            ax.axhline(acc, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
            above = kind == "centralized"
            ax.annotate(
                f"{kind} ({acc:.2f})",
                (1, acc),
                xycoords=("axes fraction", "data"),
                xytext=(-2, 3 if above else -3),
                textcoords="offset points",
                ha="right",
                va="bottom" if above else "top",
                color=TEXT_SECONDARY,
                fontsize=8,
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Round")
        ax.set_xlim(0, None)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(loc="lower center")
    axes[0].set_ylabel("Global accuracy")
    axes[0].set_ylim(0.4, 1.0)
    fig.suptitle("Convergence without DP: FedAvg vs FedProx (μ = 0.01)", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_class_accuracy(runs: list[RunResult], out: Path, split: str = "non-iid") -> Path | None:
    """Recall per blood-cell class on the official test set: Centralized vs FedAvg vs FedProx."""
    series: list[tuple[str, list[RunResult]]] = [
        (
            "Centralized",
            [r for r in runs if r.config.get("kind") == "centralized" and r.config.get("split") == split],
        ),
        ("FedAvg", [r for r in runs if _no_dp_federation(r, split, "fedavg")]),
        ("FedProx", [r for r in runs if _no_dp_federation(r, split, "fedprox")]),
    ]
    series = [(label, rs) for label, rs in series if rs and rs[0].rounds[-1].class_accuracy]
    if len(series) < 2:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    num_classes = len(BLOOD_CELL_CLASSES)
    y = np.arange(num_classes)[::-1]
    offsets = np.linspace(-0.22, 0.22, len(series))
    for slot, ((label, rs), dy) in enumerate(zip(series, offsets, strict=True)):
        recall = np.mean(
            [[r.rounds[-1].class_accuracy.get(str(c), np.nan) for c in range(num_classes)] for r in rs],
            axis=0,
        )
        ax.scatter(
            recall,
            y + dy,
            s=36,
            color=CATEGORICAL[slot],
            edgecolor="white",
            linewidth=1,
            label=label,
            zorder=3,
        )
    ax.set_yticks(y, BLOOD_CELL_CLASSES)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Recall on the official test set (share of each class classified correctly)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(0.12, 0.5))  # the empty band between recall 0.05 and 0.5
    ax.set_title(
        "Per-class accuracy, Non-IID, no DP: monocytes held by one Hospital are averaged away", loc="left"
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "class-accuracy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _no_dp_any_precision(run: RunResult, split: str) -> bool:
    c = run.config
    return (
        c.get("kind") == "federation"
        and c.get("split") == split
        and c.get("strategy") == "fedavg"
        and not math.isfinite(float(c.get("epsilon", math.inf)))
    )


TARGET_ACCURACY = {"non-iid": 0.80, "iid": 0.85}
"""Global accuracy at which "MB to reach the target" is read off, per split."""


def plot_communication(runs: list[RunResult], out: Path) -> Path | None:
    """Global accuracy against cumulative Communication volume, FedAvg float32 vs float16 (no DP)."""
    splits = [("non-iid", "Non-IID (Dirichlet α = 0.5)"), ("iid", "IID (control)")]  # noqa: RUF001
    precisions = [("float32", "float32 updates"), ("float16", "float16 updates (Update compression)")]
    measured = [r for r in runs if any(record.uplink_bytes for record in r.rounds)]
    if not any(
        _no_dp_any_precision(r, sp) and r.config.get("precision") == "float16"
        for r in measured
        for sp, _ in splits
    ):
        return None
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (split, title) in zip(axes, splits, strict=True):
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
        for slot, (precision, label) in enumerate(precisions):
            chosen = [
                r
                for r in measured
                if _no_dp_any_precision(r, split) and r.config.get("precision", "float32") == precision
            ]
            if not chosen:
                continue
            run = chosen[0]
            sent = cumulative_mb(run)
            accuracy = [r.global_accuracy for r in run.rounds]
            reached = mb_to_reach(run, target)
            suffix = f", target at {reached:.0f} MB" if reached is not None else ""
            ax.plot(sent, accuracy, color=CATEGORICAL[slot], linewidth=2, label=f"{label}{suffix}")
            if reached is not None:
                ax.plot(
                    [reached],
                    [accuracy[sent.index(reached)]],
                    marker="o",
                    markersize=7,
                    color=CATEGORICAL[slot],
                    markeredgecolor="white",
                    markeredgewidth=2,
                    zorder=3,
                )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Cumulative MB sent (Downlink + Uplink)")
        ax.set_xlim(0, None)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Global accuracy")
    axes[0].set_ylim(0.4, 1.0)
    fig.suptitle(
        "Communication volume, FedAvg without DP, 4 Hospitals: float16 updates halve the Uplink",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "communication.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _federation(
    run: RunResult, strategy: str, precision: str, epsilon: float, split: str = "non-iid"
) -> bool:
    c = run.config
    return (
        c.get("kind") == "federation"
        and c.get("split") == split
        and c.get("strategy") == strategy
        and c.get("precision", "float32") == precision
        and float(c.get("epsilon", math.inf)) == epsilon
    )


def energy_by_configuration(runs: list[RunResult]) -> list[tuple[str, float, float]]:
    """(label, CPU kWh, RAM kWh) per configuration on the Non-IID split, mean over seeds.

    Local-only adds up its four Hospitals' runs, so every row is the energy of training
    the whole Federation's data once. Configurations without energy data are skipped.
    """
    measured = [r for r in runs if r.energy is not None]

    def mean(chosen: list[RunResult]) -> tuple[float, float] | None:
        energies = [r.energy for r in chosen if r.energy is not None]
        if not energies:
            return None
        return float(np.mean([e.cpu_kwh for e in energies])), float(np.mean([e.ram_kwh for e in energies]))

    rows: list[tuple[str, float, float]] = []
    centralized = mean(
        [r for r in measured if r.config.get("kind") == "centralized" and r.config.get("split") == "non-iid"]
    )
    if centralized:
        rows.append(("Centralized", *centralized))
    local = [
        r for r in measured if r.config.get("kind") == "local-only" and r.config.get("split") == "non-iid"
    ]
    by_seed: dict[int, list[RunResult]] = defaultdict(list)
    for r in local:
        by_seed[int(r.config.get("seed", 0))].append(r)
    complete = [rs for rs in by_seed.values() if len(rs) == len({r.config.get("hospital") for r in local})]
    if complete:
        totals = [
            (sum(r.energy.cpu_kwh for r in rs if r.energy), sum(r.energy.ram_kwh for r in rs if r.energy))
            for rs in complete
        ]
        rows.append(
            (
                "Local-only (4 Hospitals)",
                float(np.mean([t[0] for t in totals])),
                float(np.mean([t[1] for t in totals])),
            )
        )
    federation = [
        ("FedAvg", "fedavg", "float32", math.inf),
        ("FedProx", "fedprox", "float32", math.inf),
        ("FedAvg, float16 updates", "fedavg", "float16", math.inf),
    ] + [(f"FedAvg, DP ε = {e:g}", "fedavg", "float32", e) for e in (8.0, 4.0, 2.0, 1.0)]
    for label, strategy, precision, epsilon in federation:
        found = mean([r for r in measured if _federation(r, strategy, precision, epsilon)])
        if found:
            rows.append((label, *found))
    return rows


def plot_energy(runs: list[RunResult], out: Path) -> Path | None:
    """Energy per configuration (Non-IID): measured CPU energy plus estimated RAM energy."""
    rows = energy_by_configuration(runs)
    if not rows:
        return None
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
        label="CPU (measured, Windows energy meter)",
    )
    ax.barh(
        y,
        ram,
        left=cpu,
        height=0.6,
        color="#c9c9c9",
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
    ax.set_xlabel("Energy per run (Wh), Non-IID split, 20 Rounds or epochs")
    ax.set_xlim(0, float((cpu + ram).max()) * 1.15)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, borderaxespad=0.3)
    fig.suptitle(
        "Energy per run: DP-SGD costs more compute, float16 updates cost none", x=0.02, ha="left", fontsize=11
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "energy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_energy_table(runs: list[RunResult], out: Path) -> Path | None:
    """Markdown table for the README: Wh per configuration and the CO2 it would emit on each grid."""
    rows = energy_by_configuration(runs)
    if not rows:
        return None
    intensity = carbon_intensity()
    header = (
        "| Configuration | Energy (Wh) | "
        + " | ".join(f"g CO2-eq, {name}" for name in COUNTRIES.values())
        + " |"
    )
    lines = [header, "|" + "---|" * (2 + len(COUNTRIES))]
    for label, cpu_kwh, ram_kwh in rows:
        kwh = cpu_kwh + ram_kwh
        cells = " | ".join(f"{kwh * intensity[code]:.2f}" for code in COUNTRIES)
        lines.append(f"| {label} | {kwh * 1000:.2f} | {cells} |")
    lines.append("")
    lines.append(
        "Grid intensities (g CO2-eq/kWh, CodeCarbon's country table): "
        + ", ".join(f"{name} {intensity[code]:.0f}" for code, name in COUNTRIES.items())
        + "."
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "energy-co2.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _kind(run: RunResult, kind: str, split: str = "non-iid") -> bool:
    return run.config.get("kind") == kind and run.config.get("split") == split


def plot_hospital_accuracy(runs: list[RunResult], out: Path) -> Path | None:
    """Hospital accuracy (each Hospital's own held-out images), Non-IID, mean over seeds."""
    local = [r for r in runs if _kind(r, "local-only")]
    series: list[tuple[str, list[float]]] = []
    if local:
        own: dict[str, list[float]] = defaultdict(list)
        for r in local:
            h = str(r.config.get("hospital"))
            own[h].append(r.rounds[-1].hospital_accuracy[h])
        series.append(("Local-only (own model)", [float(np.mean(own[h])) for h in sorted(own)]))
    for label, epsilon in (("FedAvg, no DP", math.inf), ("FedAvg, DP ε = 4", 4.0)):
        chosen = [r for r in runs if _federation(r, "fedavg", "float32", epsilon)]
        if chosen:
            hospitals = sorted(chosen[0].rounds[-1].hospital_accuracy)
            series.append(
                (
                    label,
                    [float(np.mean([r.rounds[-1].hospital_accuracy[h] for r in chosen])) for h in hospitals],
                )
            )
    if len(series) < 2:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    num_hospitals = len(series[0][1])
    y = np.arange(num_hospitals)[::-1]
    offsets = np.linspace(-0.2, 0.2, len(series))
    for slot, ((label, values), dy) in enumerate(zip(series, offsets, strict=True)):
        ax.scatter(
            values,
            y + dy,
            s=40,
            color=CATEGORICAL[slot],
            edgecolor="white",
            linewidth=1,
            label=label,
            zorder=3,
        )
    ax.set_yticks(y, [hospital_name(h) for h in range(num_hospitals)])
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Hospital accuracy (each Hospital's own held-out images), mean over seeds")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Per-Hospital accuracy, Non-IID: who gains from joining the Federation",
        x=0.02,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hospital-accuracy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _mean_sd(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if values else "n/a"


FOOTNOTE = (
    "Global accuracy and monocyte recall on the official BloodMNIST test set after 20 Rounds"
    " (or epochs). MB: Downlink + Uplink payload, all Hospitals, all Rounds."
    " Wh: CPU (measured) + RAM (estimated) per run."
)


def write_summary_table(runs: list[RunResult], out: Path) -> Path | None:
    """Markdown summary for the README: one row per configuration, means over seeds."""
    monocyte = str(BLOOD_CELL_CLASSES.index("monocyte"))
    rows: list[str] = []

    def add(
        label: str, split: str, chosen: list[RunResult], energy_runs: list[list[RunResult]] | None = None
    ) -> None:
        if not chosen:
            return
        accuracy = _mean_sd([final_accuracy(r) for r in chosen])
        mono = f"{np.mean([r.rounds[-1].class_accuracy.get(monocyte, np.nan) for r in chosen]):.2f}"
        sent = [cumulative_mb(r)[-1] for r in chosen if any(rec.uplink_bytes for rec in r.rounds)]
        mb = f"{np.mean(sent):.1f}" if sent else "n/a"
        groups = energy_runs if energy_runs is not None else [[r] for r in chosen]
        wh_values = [
            sum(r.energy.total_kwh for r in g if r.energy) * 1000 for g in groups if all(r.energy for r in g)
        ]
        wh = f"{np.mean(wh_values):.2f}" if wh_values else "n/a"
        rows.append(f"| {label} | {split} | {accuracy} | {mono} | {mb} | {wh} |")

    for split, split_label in (("non-iid", "Non-IID"), ("iid", "IID")):
        add("Centralized", split_label, [r for r in runs if _kind(r, "centralized", split)])
        local = [r for r in runs if _kind(r, "local-only", split)]
        by_seed: dict[int, list[RunResult]] = defaultdict(list)
        for r in local:
            by_seed[int(r.config.get("seed", 0))].append(r)
        add("Local-only (mean of 4 models; Wh for all 4)", split_label, local, list(by_seed.values()))
        add("FedAvg", split_label, [r for r in runs if _federation(r, "fedavg", "float32", math.inf, split)])
        add(
            "FedProx (μ = 0.01)",
            split_label,
            [r for r in runs if _federation(r, "fedprox", "float32", math.inf, split)],
        )
        add(
            "FedAvg, float16 updates",
            split_label,
            [r for r in runs if _federation(r, "fedavg", "float16", math.inf, split)],
        )
    for epsilon in (8.0, 4.0, 2.0, 1.0):
        add(
            f"FedAvg, DP ε = {epsilon:g}",
            "Non-IID",
            [r for r in runs if _federation(r, "fedavg", "float32", epsilon)],
        )
    if not rows:
        return None
    seeds = sorted({int(r.config.get("seed", 0)) for r in runs})
    lines = [
        "| Configuration | Split | Global accuracy | Monocyte recall | MB sent | Wh |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        f"Mean ± standard deviation over seeds {', '.join(map(str, seeds))}. " + FOOTNOTE,
    ]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def plot_all(runs_dir: Path, out: Path) -> list[Path]:
    """Regenerate every figure: the split from the data, the rest from the results files."""
    runs = read_all(runs_dir) if runs_dir.exists() else []
    paths = [plot_hospital_split(out)]
    optional = (
        plot_convergence(runs, out),
        plot_class_accuracy(runs, out),
        plot_communication(runs, out),
        plot_privacy_accuracy(runs, out),
        plot_energy(runs, out),
        write_energy_table(runs, out),
        plot_hospital_accuracy(runs, out),
        write_summary_table(runs, out),
    )
    paths += [p for p in optional if p is not None]
    return paths
