"""Local training and evaluation, shared by every Hospital and both baselines."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class Evaluation:
    loss: float
    accuracy: float
    num_examples: int


def train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    optimizer: torch.optim.Optimizer,
) -> float:
    """Train for one pass over `loader`. Returns the mean training loss."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    for images, labels in loader:
        if len(labels) == 0:  # Poisson sampling under DP-SGD can draw empty batches
            continue
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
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
    for images, labels in loader:
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += len(labels)
    return Evaluation(loss=total_loss / max(total, 1), accuracy=correct / max(total, 1), num_examples=total)


def sgd(model: nn.Module, lr: float, momentum: float) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
