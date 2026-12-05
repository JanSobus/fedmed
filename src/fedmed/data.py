"""Datasets and the Hospital split.

Images are held as in-memory tensors: BloodMNIST at 28x28 is ~17k images, so a
whole split fits in a few tens of MB and no lazy loading is needed.
"""

from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import torch
from medmnist import BloodMNIST  # pyright: ignore[reportMissingTypeStubs]
from torch.utils.data import DataLoader, TensorDataset

from fedmed.model import IMAGE_SIZE, IN_CHANNELS, NUM_CLASSES

type DatasetName = Literal["bloodmnist", "synthetic"]
type Split = Literal["train", "val", "test"]

SYNTHETIC_SIZES: dict[Split, int] = {"train": 256, "val": 64, "test": 128}


@dataclass(frozen=True)
class ImageSet:
    """Normalised images (N, 3, 28, 28) and integer class labels (N,)."""

    images: torch.Tensor
    labels: torch.Tensor

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, indices: np.ndarray) -> "ImageSet":
        idx = torch.as_tensor(indices, dtype=torch.long)
        return ImageSet(self.images[idx], self.labels[idx])

    def loader(
        self, batch_size: int, *, shuffle: bool, seed: int = 0
    ) -> DataLoader[tuple[torch.Tensor, ...]]:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            TensorDataset(self.images, self.labels),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
        )


def load(name: DatasetName, split: Split) -> ImageSet:
    """Load one split of a dataset. BloodMNIST is downloaded on first use."""
    if name == "bloodmnist":
        return _load_bloodmnist(split)
    return _synthetic(split)


@cache
def _load_bloodmnist(split: Split) -> ImageSet:
    ds = BloodMNIST(split=split, download=True, size=IMAGE_SIZE)
    imgs = np.asarray(ds.imgs, dtype=np.float32) / 255.0  # (N, 28, 28, 3)
    images = torch.from_numpy((imgs - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous()  # pyright: ignore[reportUnknownMemberType]
    labels = torch.from_numpy(np.asarray(ds.labels).reshape(-1).astype(np.int64))  # pyright: ignore[reportUnknownMemberType]
    return ImageSet(images, labels)


@cache
def _synthetic(split: Split) -> ImageSet:
    """A tiny, learnable stand-in for BloodMNIST: each class has its own mean image."""
    gen = torch.Generator().manual_seed(1234)
    class_means = torch.randn(NUM_CLASSES, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
    split_gen = torch.Generator().manual_seed({"train": 0, "val": 1, "test": 2}[split])
    n = SYNTHETIC_SIZES[split]
    labels = torch.randint(0, NUM_CLASSES, (n,), generator=split_gen)
    noise = torch.randn(n, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, generator=split_gen)
    return ImageSet(class_means[labels] + noise, labels)


def split_hospitals(num_examples: int, num_hospitals: int, seed: int) -> list[np.ndarray]:
    """IID Hospital split: shuffle, then deal the indices out in near-equal shares.

    Every index is assigned to exactly one Hospital, and the same seed always
    gives the same split.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_examples)
    return [np.sort(part) for part in np.array_split(order, num_hospitals)]


def hospital_train_set(name: DatasetName, hospital: int, num_hospitals: int, seed: int) -> ImageSet:
    """The training images held by one Hospital."""
    train = load(name, "train")
    parts = split_hospitals(len(train), num_hospitals, seed)
    return train.subset(parts[hospital])
