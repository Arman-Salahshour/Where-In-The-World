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
    assert result["crop_xyxy"] == [0, 0, 100, 100]
    assert result["text_removed"].shape == (100, 100, 3)
    assert (result["text_removed"][50:60, 30:50] == 0).all()
    assert result["label_changes"][0]["to"] == "scene_text"
    assert (result["text_removed"][90:100, 90:100] == 200).all()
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


def test_mixed_nearby_scene_text_becomes_metatext():
    """
    Input:
        None: Mixed labels on adjacent bottom-overlay text boxes.
    Output:
        result: Both boxes become metatext and the bottom is cropped.
    """
    image = np.full((100, 200, 3), 200, dtype=np.uint8)
    detections = [
        detection([10, 90, 40, 98], True),
        detection([45, 91, 80, 99], False),
    ]
    result = crop_and_mask_variants(
        image, detections, seed=11, mask_padding=0, crop_margin=0.02
    )
    assert result["bottom_pixels"] > 0
    assert result["text_mask_pixels"] == 0
    assert [item["is_metatext"] for item in result["refined_detections"]] == [
        True, True
    ]
    assert result["label_changes"][0]["to"] == "metatext"
    assert detections[1]["is_metatext"] is False


def test_distant_mixed_labels_become_scene_text():
    """
    Input:
        None: Edge metatext and a distant independent scene-text box.
    Output:
        result: Both boxes are masked rather than cropping an edge.
    """
    image = np.full((100, 200, 3), 200, dtype=np.uint8)
    detections = [
        detection([10, 90, 40, 99], True),
        detection([120, 30, 145, 40], False),
    ]
    result = crop_and_mask_variants(
        image, detections, seed=15, mask_padding=0, crop_margin=0.02
    )
    assert result["crop_xyxy"] == [0, 0, 200, 100]
    assert (result["text_removed"][90:99, 10:40] == 0).all()
    assert (result["text_removed"][30:40, 120:145] == 0).all()
    assert all(
        not item["is_metatext"] for item in result["refined_detections"]
    )


def test_near_and_far_scene_text_groups_share_image_label():
    """
    Input:
        None: One edge overlay with a nearby and a distant scene region.
    Output:
        result: One distant scene region makes every detection scene text.
    """
    from g07.masking import refine_metatext_labels

    detections = [
        detection([5, 90, 30, 99], True),
        detection([35, 92, 60, 99], False),
        detection([150, 30, 175, 40], False),
    ]
    refined, changes = refine_metatext_labels(detections, 200, 100)
    assert [item["is_metatext"] for item in refined] == [False, False, False]
    assert len(changes) == 1


def test_pure_scene_or_metatext_classification_is_unchanged():
    """
    Input:
        None: OCR detections without mixed classes.
    Output:
        result: Refinement preserves the original classifications.
    """
    from g07.masking import refine_metatext_labels

    for flag in (True, False):
        detections = [detection([5, 5, 10, 12], flag)]
        refined, changes = refine_metatext_labels(detections, 100, 100)
        assert refined[0]["is_metatext"] is flag
        assert changes == []

@pytest.mark.parametrize(
    ("image_id", "boxes", "metatext_index"),
    [
        (
            "407530314064527",
            [[643, 413, 837, 431], [709, 443, 847, 463]],
            0,
        ),
        (
            "407530314064527",
            [[643, 413, 837, 431], [709, 443, 847, 463]],
            1,
        ),
        (
            "483609196302242",
            [
                [645, 411, 837, 431],
                [707, 427, 851, 447],
                [707, 443, 847, 463],
            ],
            0,
        ),
        (
            "483609196302242",
            [
                [645, 411, 837, 431],
                [707, 427, 851, 447],
                [707, 443, 847, 463],
            ],
            2,
        ),
    ],
)
def test_dashcam_overlay_group_is_refined_and_fully_cropped(
    image_id,
    boxes,
    metatext_index,
):
    """
    Input:
        image_id: Known dashcam image ID used for the regression case.
        boxes: Actual OCR rectangles for this dashcam overlay.
        metatext_index: OCR box initially assigned the metatext label.
    Output:
        result: Nearby mixed labels become metatext regardless of anchor box.
    """
    image = np.full((512, 910, 3), 200, dtype=np.uint8)
    regions = [
        detection(box, index == metatext_index)
        for index, box in enumerate(boxes)
    ]

    result = crop_and_mask_variants(
        image,
        regions,
        crop_margin=0.03,
        mask_padding=0,
    )

    assert all(item["is_metatext"] for item in result["refined_detections"])
    assert result["crop_xyxy"][3] <= min(box[1] for box in boxes) - 15
    assert result["text_mask_pixels"] == 0
    assert len(result["label_changes"]) == len(boxes) - 1
    assert image_id in {"407530314064527", "483609196302242"}


def test_nearby_group_without_an_edge_anchor_is_still_promoted():
    """
    Input:
        None: Mixed OCR boxes close together away from the image border.
    Output:
        result: Proximity changes labels without requiring an edge anchor.
    """
    from g07.masking import refine_metatext_labels

    regions = [
        detection([20, 35, 55, 42], True),
        detection([21, 45, 56, 52], False),
    ]
    refined, changes = refine_metatext_labels(regions, 100, 100)

    assert [item["is_metatext"] for item in refined] == [True, True]
    assert len(changes) == 1
    assert changes[0]["to"] == "metatext"


def test_top_and_bottom_groups_are_both_cropped():
    """
    Input:
        None: Separate top and bottom metatext groups.
    Output:
        result: Both overlay groups contribute to the crop boundaries.
    """
    image = np.full((200, 200, 3), 120, dtype=np.uint8)
    regions = [
        detection([50, 1, 80, 12], True),
        detection([55, 16, 90, 24], True),
        detection([50, 180, 80, 195], True),
    ]

    result = crop_and_mask_variants(image, regions, crop_margin=0.01)

    assert result["top_pixels"] >= 26
    assert result["bottom_pixels"] >= 22
    assert result["text_mask_pixels"] == 0


def test_image_level_refinement_never_keeps_both_labels():
    """
    Input:
        None: A mixed image with nearby and distant scene-text boxes.
    Output:
        result: Every box receives the same final image-level classification.
    """
    from g07.masking import refine_metatext_labels

    regions = [
        detection([10, 90, 40, 99], True),
        detection([45, 91, 80, 99], False),
        detection([120, 20, 150, 35], False),
    ]
    refined, changes = refine_metatext_labels(regions, 200, 100)
    assert not any(item["is_metatext"] for item in refined)
    assert len(changes) == 1

    distant_regions = [
        detection([10, 90, 40, 99], True),
        detection([120, 20, 150, 35], False),
    ]
    refined, changes = refine_metatext_labels(distant_regions, 200, 100)
    assert not any(item["is_metatext"] for item in refined)
    assert len(changes) == 1
