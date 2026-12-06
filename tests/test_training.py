from typing import override

import pytest
import torch
from torch import nn

from fedmed.data import ImageSet, load
from fedmed.model import NUM_CLASSES, Net
from fedmed.training import evaluate, sgd, stream_seed, train_epoch


class _AlwaysPredicts(nn.Module):
    """A stand-in model that predicts the same class for every image."""

    def __init__(self, cls: int) -> None:
        super().__init__()
        self.cls: int = cls

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(len(x), NUM_CLASSES)
        logits[:, self.cls] = 1.0
        return logits


def test_per_class_accuracy_is_recall_for_each_class_present() -> None:
    labels = torch.tensor([0, 0, 0, 1, 1, 3])
    images = ImageSet(torch.zeros(len(labels), 3, 28, 28), labels)
    ev = evaluate(_AlwaysPredicts(0), images.loader(4, shuffle=False))
    assert ev.accuracy == pytest.approx(3 / 6)
    assert ev.class_accuracy == {0: 1.0, 1: 0.0, 3: 0.0}  # classes absent from the data are omitted


def _drift_after_one_epoch(proximal_mu: float) -> float:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]
    model = Net()
    anchor = [p.detach().clone() for p in model.parameters()]
    loader = load("synthetic", "train").loader(32, shuffle=True)
    train_epoch(model, loader, sgd(model, 0.05, 0.9), proximal_mu=proximal_mu, anchor=anchor)
    return float(sum(((p.detach() - a) ** 2).sum() for p, a in zip(model.parameters(), anchor, strict=True)))


def test_fedprox_term_keeps_local_weights_closer_to_the_shared_model() -> None:
    assert _drift_after_one_epoch(proximal_mu=1.0) < 0.8 * _drift_after_one_epoch(proximal_mu=0.0)


def test_fedprox_needs_an_anchor() -> None:
    model = Net()
    with pytest.raises(ValueError, match="anchor"):
        train_epoch(model, load("synthetic", "train").loader(32, shuffle=True), sgd(model, 0.05, 0.9), 0.1)


def test_stream_seeds_never_repeat_across_training_seeds() -> None:
    # With `seed + round`, seed 1 in Round r reused seed 0's batches from Round r + 1.
    seen: dict[int, tuple[int, int, int]] = {}
    for seed in range(3):
        for step in range(21):
            for stream in (0, 1, 2, 3, 99):
                value = stream_seed(seed, step, stream)
                assert value not in seen, (seed, step, stream, seen.get(value))
                seen[value] = (seed, step, stream)


def test_stream_seed_rejects_steps_that_would_overlap() -> None:
    with pytest.raises(ValueError, match="step and stream"):
        stream_seed(0, 100)
