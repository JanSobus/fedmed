import torch
from opacus.validators import ModuleValidator  # pyright: ignore[reportMissingTypeStubs]

from fedmed.model import IMAGE_SIZE, IN_CHANNELS, NUM_CLASSES, Net, count_parameters


def test_maps_a_batch_of_images_to_class_logits() -> None:
    logits = Net()(torch.zeros(5, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
    assert logits.shape == (5, NUM_CLASSES)


def test_is_accepted_by_opacus_for_dp_sgd() -> None:
    assert ModuleValidator.validate(Net(), strict=False) == []


def test_is_small_enough_for_dp_sgd() -> None:
    assert 50_000 <= count_parameters(Net()) <= 100_000
