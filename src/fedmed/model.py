"""The classifier every Hospital, the Server and both baselines share.

The architecture is adapted from the small CNN used for DP-SGD by Papernot et al.
(2021, "Tempered Sigmoid Activations for Deep Learning with Differential Privacy"):
two strided conv blocks with tanh activations and a two-layer classifier. Changes:
3 input channels and 8 classes for BloodMNIST, wider conv layers, and GroupNorm
after each conv. GroupNorm normalises each image on its own, which DP-SGD needs;
BatchNorm mixes statistics across a batch and is rejected by Opacus.
"""

from typing import override

import torch
from torch import nn

NUM_CLASSES = 8
IN_CHANNELS = 3
IMAGE_SIZE = 28


class Net(nn.Module):
    """Small DP-SGD-friendly CNN for 3x28x28 images."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features: nn.Sequential = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 32, kernel_size=8, stride=2, padding=3),  # 28 -> 14
            nn.GroupNorm(8, 32),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=1),  # 14 -> 13
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # 13 -> 5
            nn.GroupNorm(8, 64),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=1),  # 5 -> 4
        )
        self.classifier: nn.Sequential = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 32),
            nn.Tanh(),
            nn.Linear(32, num_classes),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
