import numpy as np
import pytest

from fedmed.data import HOLDOUT_FRACTION, MIN_SHARE, hospital_data, split_hospitals

NUM_CLASSES = 8


def _labels(n: int = 4000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, NUM_CLASSES, n)


def _skew(labels: np.ndarray, parts: list[np.ndarray]) -> float:
    """Mean total-variation distance between each Hospital's class mix and the overall mix."""
    overall = np.bincount(labels, minlength=NUM_CLASSES) / len(labels)
    mixes = [np.bincount(labels[p], minlength=NUM_CLASSES) / len(p) for p in parts]
    return float(np.mean([0.5 * np.abs(m - overall).sum() for m in mixes]))


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_every_image_goes_to_exactly_one_hospital(alpha: float | None) -> None:
    labels = _labels()
    parts = split_hospitals(labels, num_hospitals=4, seed=0, alpha=alpha)
    assert len(parts) == 4
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_same_seed_gives_same_split(alpha: float | None) -> None:
    labels = _labels()
    a = split_hospitals(labels, 4, seed=7, alpha=alpha)
    b = split_hospitals(labels, 4, seed=7, alpha=alpha)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_non_iid_split_is_much_more_skewed_than_iid() -> None:
    labels = _labels()
    iid = _skew(labels, split_hospitals(labels, 4, seed=0, alpha=None))
    non_iid = _skew(labels, split_hospitals(labels, 4, seed=0, alpha=0.5))
    assert iid < 0.05
    assert non_iid > 4 * iid


def test_no_hospital_is_left_with_a_degenerate_share() -> None:
    labels = _labels()
    for seed in range(10):
        parts = split_hospitals(labels, 4, seed=seed, alpha=0.5)
        assert min(len(p) for p in parts) >= MIN_SHARE * len(labels) / 4


def test_hospital_test_images_are_held_out_from_its_training_images() -> None:
    data = hospital_data("synthetic", hospital=0, num_hospitals=2, split_seed=0, alpha=0.5)
    train = {x.numpy().tobytes() for x in data.train.images}
    test = {x.numpy().tobytes() for x in data.test.images}
    assert train.isdisjoint(test)
    total = len(data.train) + len(data.test)
    assert len(data.test) == round(HOLDOUT_FRACTION * total)
