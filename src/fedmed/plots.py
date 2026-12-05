"""The README figures, drawn from the data split and the results files.

Style: categorical hues in a fixed, colour-blind-validated order (one per class,
never cycled), thin bars with a white gap between stacked segments, recessive
grid and axes, text in neutral inks rather than series colours.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from fedmed.data import DatasetName, load, split_hospitals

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
    fig.legend(  # pyright: ignore[reportUnknownMemberType]
        handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), title="Blood-cell class"
    )
    fig.suptitle("How BloodMNIST is split across the four Hospitals", x=0.02, ha="left", fontsize=11)  # pyright: ignore[reportUnknownMemberType]
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hospital-split.png"
    fig.savefig(path)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)
    return path


def plot_all(runs_dir: Path, out: Path) -> list[Path]:
    """Regenerate every figure. `runs_dir` feeds the results-based figures (later tickets)."""
    del runs_dir
    return [plot_hospital_split(out)]
