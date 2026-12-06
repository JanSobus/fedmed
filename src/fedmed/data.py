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
"""BloodMNIST's class names, in label order."""

EVAL_BATCH_SIZE = 512
"""Batch size for evaluation only; it has no effect on results, just on speed."""

type DatasetName = Literal["bloodmnist", "synthetic"]
DATASET_LABELS: dict[str, str] = {"bloodmnist": "BloodMNIST", "synthetic": "synthetic data"}
type DatasetPart = Literal["train", "val", "test"]
"""One of a dataset's official parts (not to be confused with the Hospital split)."""

SYNTHETIC_SIZES: dict[DatasetPart, int] = {"train": 256, "val": 64, "test": 128}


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

    def eval_loader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        """Unshuffled batches for evaluation."""
        return self.loader(EVAL_BATCH_SIZE, shuffle=False)


def load(name: DatasetName, part: DatasetPart) -> ImageSet:
    """Load one part of a dataset. BloodMNIST is downloaded on first use."""
    if name == "bloodmnist":
        return _load_bloodmnist(part)
    return _synthetic(part)


@cache
def _load_bloodmnist(part: DatasetPart) -> ImageSet:
    ds = BloodMNIST(split=part, download=True, size=IMAGE_SIZE)
    imgs = np.asarray(ds.imgs, dtype=np.float32) / 255.0  # (N, 28, 28, 3)
    images = torch.from_numpy((imgs - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous()  # pyright: ignore[reportUnknownMemberType]
    labels = torch.from_numpy(np.asarray(ds.labels).reshape(-1).astype(np.int64))  # pyright: ignore[reportUnknownMemberType]
    return ImageSet(images, labels)


@cache
def _synthetic(part: DatasetPart) -> ImageSet:
    """A tiny, learnable stand-in for BloodMNIST: each class has its own mean image."""
    gen = torch.Generator().manual_seed(1234)
    class_means = torch.randn(NUM_CLASSES, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
    part_gen = torch.Generator().manual_seed({"train": 0, "val": 1, "test": 2}[part])
    n = SYNTHETIC_SIZES[part]
    labels = torch.randint(0, NUM_CLASSES, (n,), generator=part_gen)
    noise = torch.randn(n, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, generator=part_gen)
    return ImageSet(class_means[labels] + noise, labels)


HOLDOUT_FRACTION = 0.2
"""Share of each Hospital's images held out as its own test set."""

MIN_SHARE = 0.25
"""Each Hospital gets at least this fraction of an equal share, so none is degenerate."""


@dataclass(frozen=True)
class HospitalData:
    """What one Hospital holds: images to train on and its own held-out test images."""

    train: ImageSet
    test: ImageSet


def split_hospitals(
    labels: np.ndarray, num_hospitals: int, seed: int, alpha: float | None = None
) -> list[np.ndarray]:
    """Assign every image index to exactly one Hospital.

    With `alpha=None` the split is IID: shuffle and deal out near-equal shares.
    Otherwise it is Non-IID: for each class, the share each Hospital receives is
    drawn from a Dirichlet(alpha) distribution, so smaller alpha gives Hospitals
    more different class mixes and sizes (label and quantity skew). Draws that
    leave a Hospital below MIN_SHARE of an equal share are redrawn. The same seed
    always gives the same split.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    if alpha is None:
        order = rng.permutation(n)
        return [np.sort(part) for part in np.array_split(order, num_hospitals)]

    min_size = int(MIN_SHARE * n / num_hospitals)
    for _ in range(1000):
        parts: list[list[np.ndarray]] = [[] for _ in range(num_hospitals)]
        for cls in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == cls))
            shares = rng.dirichlet(np.full(num_hospitals, alpha))
            cuts = (np.cumsum(shares)[:-1] * len(idx)).astype(int)
            for hospital, chunk in enumerate(np.split(idx, cuts)):
                parts[hospital].append(chunk)
        result = [np.sort(np.concatenate(p)) for p in parts]
        if min(len(r) for r in result) >= min_size:
            return result
    raise RuntimeError(f"No Dirichlet split with alpha={alpha} gave every Hospital >= {min_size} images")


def hospital_data(
    name: DatasetName, hospital: int, num_hospitals: int, split_seed: int, alpha: float | None
) -> HospitalData:
    """One Hospital's share of the official training set, minus a held-out test set."""
    train = load(name, "train")
    parts = split_hospitals(train.labels.numpy(), num_hospitals, split_seed, alpha)
    indices = np.random.default_rng([split_seed, hospital]).permutation(parts[hospital])
    n_test = round(HOLDOUT_FRACTION * len(indices))
    return HospitalData(
        train=train.subset(np.sort(indices[n_test:])), test=train.subset(np.sort(indices[:n_test]))
    )
