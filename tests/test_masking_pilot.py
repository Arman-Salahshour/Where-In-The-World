import numpy as np
import pytest
from g07.masking import random_area_matched_mask


def test_random_area_matched_mask():
    mask = np.zeros((40, 60), dtype=bool)
    mask[3:10, 5:14] = True
    first = random_area_matched_mask(mask, np.random.default_rng(42))
    second = random_area_matched_mask(mask, np.random.default_rng(42))
    assert first.shape == mask.shape
    assert first.dtype == bool
    assert first.sum() == mask.sum()
    assert np.array_equal(first, second)


def test_empty_mask():
    assert not random_area_matched_mask(np.zeros((5, 5), bool), np.random.default_rng(1)).any()


def test_invalid_mask():
    with pytest.raises(ValueError):
        random_area_matched_mask(np.zeros((2, 3, 4)), np.random.default_rng(1))
