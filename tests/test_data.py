import numpy as np

from fedmed.data import split_hospitals


def test_every_image_goes_to_exactly_one_hospital() -> None:
    parts = split_hospitals(num_examples=1001, num_hospitals=4, seed=0)
    assert len(parts) == 4
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(1001))


def test_same_seed_gives_same_split() -> None:
    a = split_hospitals(500, 4, seed=7)
    b = split_hospitals(500, 4, seed=7)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
