"""Tests for text-mask placement and preservation of untouched pixels."""

import numpy as np
import pytest

from g07.interfaces import Box
from g07.masking import apply_blackout, apply_blur, boxes_to_mask


def make_box(xyxy):
    return Box(xyxy=xyxy, label="text", score=0.9)


def test_mask_matches_text_box():
    mask = boxes_to_mask(100, 80, [make_box((20, 30, 60, 50))])
    expected = np.zeros((80, 100), dtype=bool)
    expected[30:50, 20:60] = True
    np.testing.assert_array_equal(mask, expected)


def test_fractional_box_alignment_within_one_pixel():
    mask = boxes_to_mask(100, 80, [make_box((20.4, 30.4, 59.6, 49.6))])
    expected = np.zeros((80, 100), dtype=bool)
    expected[30:50, 20:60] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("method", ["blackout", "blur"])
def test_pixels_outside_mask_unchanged(method):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(80, 100, 3), dtype=np.uint8)
    original = image.copy()
    mask = boxes_to_mask(100, 80, [make_box((20, 30, 60, 50))], padding=2)
    result = apply_blackout(image, mask) if method == "blackout" else apply_blur(image, mask)
    np.testing.assert_array_equal(result[~mask], image[~mask])
    np.testing.assert_array_equal(image, original)
    assert np.any(result[mask] != image[mask])
    if method == "blackout":
        assert np.all(result[mask] == 0)


def test_padding_and_clipping():
    mask = boxes_to_mask(10, 10, [make_box((0, 0, 2, 2))], padding=2)
    assert mask[:4, :4].all()
    assert mask.sum() == 16


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        apply_blackout(np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((8, 8), dtype=bool))
