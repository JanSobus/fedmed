"""Local training and evaluation, shared by every Hospital and both baselines."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


def stream_seed(seed: int, step: int, stream: int = 0) -> int:
    """The seed for one Round (or epoch) of one random stream, e.g. one Hospital's training.

    Distinct for every (training seed, step, stream) with step < 100 and stream < 100,
    so two training seeds never share batch orders or DP noise. (`seed + step` would
    give seed 1 in Round r the same batches as seed 0 in Round r + 1.)
    """
    if not (0 <= step < 100 and 0 <= stream < 100):
        raise ValueError(f"step and stream must be in [0, 100), got {step} and {stream}")
    return seed * 10_000 + step * 100 + stream


@dataclass(frozen=True)
class Evaluation:
    loss: float
    accuracy: float
    num_examples: int
    class_accuracy: dict[int, float]
    """Recall per class (share of that class's images classified correctly), for classes present."""


def train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    optimizer: torch.optim.Optimizer,
    proximal_mu: float = 0.0,
    anchor: list[torch.Tensor] | None = None,
) -> float:
    """Train for one pass over `loader`. Returns the mean training loss (without the proximal term).

    With `proximal_mu > 0` (FedProx), adds (mu / 2) * ||w - anchor||^2 to every step's
    loss, pulling the Hospital's weights towards the shared model it started from.
    """
    if proximal_mu > 0 and anchor is None:
        raise ValueError("FedProx needs the shared model's weights as the anchor")
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    for images, labels in loader:
        if len(labels) == 0:  # Poisson sampling under DP-SGD can draw empty batches
            continue
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        objective = loss
        if proximal_mu > 0 and anchor is not None:
            drift = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor, strict=True))
            objective = loss + (proximal_mu / 2) * drift
        objective.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        total += len(labels)
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader[tuple[torch.Tensor, ...]]) -> Evaluation:
    """Mean cross-entropy loss and accuracy over `loader`."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_total: torch.Tensor | None = None
    per_class_correct: torch.Tensor | None = None
    for images, labels in loader:
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        hits = logits.argmax(dim=1) == labels
        correct += int(hits.sum().item())
        total += len(labels)
        n = torch.bincount(labels, minlength=logits.shape[1])
        c = torch.bincount(labels[hits], minlength=logits.shape[1])
        per_class_total = n if per_class_total is None else per_class_total + n
        per_class_correct = c if per_class_correct is None else per_class_correct + c
    class_accuracy: dict[int, float] = {}
    if per_class_total is not None and per_class_correct is not None:
        for cls in range(len(per_class_total)):
            n, c = int(per_class_total[cls]), int(per_class_correct[cls])
            if n > 0:
                class_accuracy[cls] = c / n
    return Evaluation(
        loss=total_loss / max(total, 1),
        accuracy=correct / max(total, 1),
        num_examples=total,
        class_accuracy=class_accuracy,
    )


def sgd(model: nn.Module, lr: float, momentum: float) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
