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
from fedmed.results import RunResult, read_all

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
    for x, m in zip(xs, means, strict=True):
        ax.annotate(
            f"{m:.2f}",
            (x, m),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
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
        f"Privacy vs accuracy: Non-IID FedAvg, Patient-level DP ({seeds} seed(s), mean ± std)", loc="left"
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "privacy-accuracy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_all(runs_dir: Path, out: Path) -> list[Path]:
    """Regenerate every figure: the split from the data, the rest from the results files."""
    runs = read_all(runs_dir) if runs_dir.exists() else []
    paths = [plot_hospital_split(out)]
    paths += [p for p in (plot_privacy_accuracy(runs, out),) if p is not None]
    return paths
