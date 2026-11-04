"""Tests for metatext cropping, scene masking, and reproducible controls."""

import numpy as np
import pytest

from g07.masking import crop_and_mask_variants
from g07.masking import plan_metatext_crop


def detection(xyxy, is_metatext):
    """
    Input:
        xyxy: OCR bounding rectangle.
        is_metatext: Whether OCR region is an overlay.
    Output:
        record: Detection dictionary accepted by the masking pipeline.
    """
    return {"xyxy": xyxy, "is_metatext": is_metatext}


def test_top_metatext_crop_removes_margin():
    crop = plan_metatext_crop(
        100, 100, [detection([10, 2, 60, 10], True)],
        margin_fraction=0.05,
    )
    assert crop["crop_xyxy"] == [0, 15, 100, 100]


def test_bottom_metatext_crop_removes_margin():
    crop = plan_metatext_crop(
        100, 100, [detection([10, 90, 60, 99], True)],
        margin_fraction=0.05,
    )
    assert crop["crop_xyxy"] == [0, 0, 100, 85]


def test_mixed_crop_and_scene_mask():
    image = np.full((100, 100, 3), 200, dtype=np.uint8)
    regions = [
        detection([5, 0, 40, 10], True),
        detection([30, 50, 50, 60], False),
    ]
    result = crop_and_mask_variants(
        image, regions, seed=7, mask_padding=0, crop_margin=0.05
    )
    assert result["crop_xyxy"] == [0, 15, 100, 100]
    assert result["text_removed"].shape == (85, 100, 3)
    assert (result["text_removed"][35:45, 30:50] == 0).all()
    assert (result["text_removed"][0:10, 0:10] == 200).all()
    assert result["text_mask_pixels"] == result["random_mask_pixels"]
    assert result["random_mask_complete"]
    assert np.array_equal(image, np.full_like(image, 200))
    second = crop_and_mask_variants(
        image, regions, seed=7, mask_padding=0, crop_margin=0.05
    )
    np.testing.assert_array_equal(result["random_masked"], second["random_masked"])


def test_middle_metatext_masked_without_dangerous_crop():
    image = np.full((100, 100, 3), 100, dtype=np.uint8)
    result = crop_and_mask_variants(
        image, [detection([30, 40, 50, 50], True)],
        seed=8, mask_padding=0,
    )
    assert result["crop_xyxy"] == [0, 0, 100, 100]
    assert (result["text_removed"][40:50, 30:50] == 0).all()
    assert result["remaining_metatext_count"] == 1


def test_no_text_identical_variants():
    image = np.full((30, 30, 3), 128, dtype=np.uint8)
    result = crop_and_mask_variants(image, [], seed=3)
    np.testing.assert_array_equal(result["text_removed"], image)
    np.testing.assert_array_equal(result["random_masked"], image)


def test_invalid_crop_rejected():
    with pytest.raises(ValueError):
        plan_metatext_crop(100, 100, [], margin_fraction=-0.1)


def test_unplaceable_control_does_not_use_random_pixels():
    """
    Input:
        None: An OCR region too large to relocate without overlap.
    Output:
        result: Incomplete control contains no scattered-pixel fallback.
    """
    image = np.full((10, 10, 3), 200, dtype=np.uint8)
    result = crop_and_mask_variants(
        image,
        [detection([1, 1, 9, 9], False)],
        seed=42,
        mask_padding=0,
        random_attempts=10,
    )

    assert result["text_mask_pixels"] == 64
    assert result["random_mask_pixels"] == 0
    assert not result["random_mask_complete"]
    assert result["random_mask_boxes_xyxy"] == []
    np.testing.assert_array_equal(result["random_masked"], image)


def test_relocated_control_is_a_rectangle():
    """
    Input:
        None: A single OCR rectangle in an otherwise empty image.
    Output:
        result: Random mask is one full rectangle with matching dimensions.
    """
    image = np.full((80, 100, 3), 200, dtype=np.uint8)
    result = crop_and_mask_variants(
        image,
        [detection([10, 10, 30, 20], False)],
        seed=7,
        mask_padding=0,
    )

    assert result["random_mask_complete"]
    assert len(result["random_mask_boxes_xyxy"]) == 1
    x0, y0, x1, y1 = result["random_mask_boxes_xyxy"][0]
    assert (x1 - x0, y1 - y0) == (20, 10)
    assert (result["random_masked"][y0:y1, x0:x1] == 0).all()
