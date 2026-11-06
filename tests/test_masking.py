"""Regression tests for OCR masking, refinement, and the visual smoke demo."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from PIL import Image
import g07.constants as C
from g07.interfaces import Box
from g07.masking import apply_blackout
from g07.masking import apply_blur
from g07.masking import boxes_to_mask
from g07.masking import crop_and_mask_variants
from g07.masking import image_dimensions
from g07.masking import load_ocr_annotations
from g07.masking import plan_metatext_crop
from g07.masking import random_area_matched_mask
from g07.masking import stable_seed
from scripts.run_masking_smoke_30 import classify_detections
from scripts.run_masking_smoke_30 import compare_images
from scripts.run_masking_smoke_30 import select_images

# Step: Tests formerly in test_masking.py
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

# Step: Tests formerly in test_masking_pilot.py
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

# Step: Tests formerly in test_ocr_mask_variants.py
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
    assert result["remaining_metatext_count"] == 0
    assert not result["refined_detections"][0]["is_metatext"]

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

def test_nearby_group_outside_edge_zone_becomes_scene_text():
    """
    Input:
        None: Mixed OCR boxes close together away from the image border.
    Output:
        result: Proximity alone cannot promote boxes outside the edge zones.
    """
    from g07.masking import refine_metatext_labels

    regions = [
        detection([20, 35, 55, 42], True),
        detection([21, 45, 56, 52], False),
    ]
    refined, changes = refine_metatext_labels(regions, 100, 100)

    assert [item["is_metatext"] for item in refined] == [False, False]
    assert len(changes) == 1
    assert changes[0]["to"] == "scene_text"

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

# Step: Tests formerly in test_masking_smoke_30_selection.py
def test_select_images_uses_refined_labels(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Temporary directory for test images and OCR annotations.
        monkeypatch: Fixture replacing project paths and Parquet loading.
    Output:
        result: Confirms each group reflects refinement, not original labels.
    """
    image_root = tmp_path / "images_root"
    source_dir = tmp_path / "ocr_test"
    source_dir.mkdir()
    records = [
        (
            "nearby",
            [
                {"xyxy": [60, 78, 80, 85], "is_metatext": True},
                {"xyxy": [65, 88, 85, 94], "is_metatext": False},
            ],
            "metatext_only",
        ),
        (
            "far",
            [
                {"xyxy": [60, 78, 80, 85], "is_metatext": True},
                {"xyxy": [5, 5, 25, 15], "is_metatext": False},
            ],
            "scene_text_only",
        ),
        (
            "pure",
            [{"xyxy": [5, 5, 20, 15], "is_metatext": True}],
            "metatext_only",
        ),
        (
            "empty",
            [],
            "no_text",
        ),
    ]
    # A distant scene box overrides nearby mixed pairs.
    records.append((
        "mixed_near_and_far",
        [
            {"xyxy": [60, 78, 80, 85], "is_metatext": True},
            {"xyxy": [65, 88, 85, 94], "is_metatext": False},
            {"xyxy": [5, 5, 20, 15], "is_metatext": False},
        ],
        "scene_text_only",
    ))
    rows = []
    annotations = []
    for image_id, detections, _ in records:
        relative = f"images/test/{image_id}.jpg"
        path = image_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(path)
        rows.append({"id": image_id, "image_path": relative})
        annotations.append({"image_id": image_id, "detections": detections})

    (source_dir / "ocr_text.json").write_text(
        json.dumps(annotations), encoding="utf-8"
    )
    monkeypatch.setattr(C, "OSV5M", image_root)
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame(rows))

    selected = select_images(source_dir, number_per_group=1)
    ids = {
        group: selected[group][0][0]["id"]
        for group in selected
    }
    assert ids == {
        "metatext_only": "nearby",
        "scene_text_only": "far",
        "no_text": "empty",
    }
    assert selected["metatext_only"][0][0]["id"] == "nearby"

def test_selection_does_not_mutate_annotations(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Temporary data directory.
        monkeypatch: Fixture for data paths and mocked Parquet loader.
    Output:
        result: Verifies refined selection leaves original annotations intact.
    """
    image_root = tmp_path / "images"
    source_dir = tmp_path / "annotations"
    source_dir.mkdir()
    for image_id in ("a", "b", "c", "d"):
        path = image_root / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(path)

    annotations = [
        {"image_id": "a", "detections": [
            {"xyxy": [60, 78, 80, 85], "is_metatext": True},
            {"xyxy": [65, 88, 85, 94], "is_metatext": False},
        ]},
        {"image_id": "b", "detections": [
            {"xyxy": [60, 78, 80, 85], "is_metatext": True},
            {"xyxy": [5, 5, 20, 15], "is_metatext": False},
        ]},
        {"image_id": "c", "detections": [
            {"xyxy": [60, 78, 80, 85], "is_metatext": True},
            {"xyxy": [65, 88, 85, 94], "is_metatext": False},
            {"xyxy": [5, 5, 20, 15], "is_metatext": False},
        ]},
        {"image_id": "d", "detections": []},
    ]
    original = json.dumps(annotations)
    (source_dir / "ocr_text.json").write_text(original, encoding="utf-8")
    monkeypatch.setattr(C, "OSV5M", image_root)
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame([
        {"id": rec["image_id"], "image_path": f"{rec['image_id']}.jpg"}
        for rec in annotations
    ]))
    selected = select_images(source_dir, number_per_group=1)
    assert len(selected) == 3
    assert (source_dir / "ocr_text.json").read_text(encoding="utf-8") == original

# Step: Tests formerly in test_masking_cleanup.py
def test_overlapping_ocr_boxes_preserve_exact_union_area():
    """
    Input:
        None: Two overlapping text rectangles.
    Output:
        result: Random control preserves both shapes and union pixel count.
    """
    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    detections = [
        {"xyxy": [12, 12, 42, 32], "is_metatext": False},
        {"xyxy": [30, 22, 65, 42], "is_metatext": False},
    ]
    result = crop_and_mask_variants(
        image, detections, seed=8, mask_padding=2
    )

    assert result["random_mask_complete"]
    assert result["random_mask_pixels"] == result["text_mask_pixels"]
    assert len(result["random_mask_boxes_xyxy"]) == 2

    original = result["text_removed"][:, :, 0] == 0
    control = result["random_masked"][:, :, 0] == 0
    assert not np.any(original & control)
    for rect in result["random_mask_boxes_xyxy"]:
        x0, y0, x1, y1 = rect
        assert np.all(control[y0:y1, x0:x1])

def test_seed_and_annotation_helpers(tmp_path):
    """
    Input:
        tmp_path: Temporary annotation directory.
    Output:
        result: Seeds and OCR records load reproducibly.
    """
    path = tmp_path / "ocr_text.json"
    path.write_text(
        json.dumps([{"image_id": "42", "detections": []}]),
        encoding="utf-8",
    )
    assert load_ocr_annotations(path)["42"]["detections"] == []
    assert stable_seed("42", 7) == stable_seed("42", 7)
    assert stable_seed("42", 7) != stable_seed("43", 7)

def test_smoke_selection_reads_no_images_when_categories_are_single_label(
    tmp_path, monkeypatch,
):
    """
    Input:
        tmp_path: Image and OCR fixture paths.
        monkeypatch: Test dependencies.
    Output:
        result: Single-class candidates do not require Pillow image opens.
    """
    image_root = tmp_path / "images"
    source = tmp_path / "source"
    source.mkdir()
    records = {
        "meta": [{"xyxy": [1, 1, 5, 5], "is_metatext": True}],
        "scene": [{"xyxy": [1, 1, 5, 5], "is_metatext": False}],
        "empty": [],
    }
    for image_id in records:
        file_path = image_root / f"{image_id}.jpg"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.touch()
    (source / "ocr_text.json").write_text(
        json.dumps([
            {"image_id": image_id, "detections": detections}
            for image_id, detections in records.items()
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(C, "OSV5M", image_root)
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda _: pd.DataFrame([
            {"id": image_id, "image_path": f"{image_id}.jpg"}
            for image_id in records
        ]),
    )
    def fail_open(*args, **kwargs):
        raise AssertionError("Single-label selection must not open images")

    monkeypatch.setattr(Image, "open", fail_open)
    selection = select_images(source, number_per_group=1)
    assert all(len(group) == 1 for group in selection.values())

def test_dimensions_prefer_annotation_over_image(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Nonexistent image file location.
        monkeypatch: Fails on unwanted image reads.
    Output:
        result: Dimensions returned directly from OCR metadata.
    """
    def fail_open(*args, **kwargs):
        raise AssertionError("Should not open the image")

    monkeypatch.setattr(Image, "open", fail_open)
    assert image_dimensions(
        tmp_path / "missing.jpg",
        row={"width": 100, "height": 40},
        annotation={"width": 910, "height": 512},
    ) == (910, 512)

# Step: Tests formerly in test_metatext_refinement_review.py
def test_before_after_comparisons_are_saved(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Temporary directory for source and output files.
        monkeypatch: Fixture replacing project paths and Parquet loading.
    Output:
        result: Verifies comparison PNGs and label-change reports are written.
    """
    image_ids = ("483609196302242", "1185268718977105")
    image_root = tmp_path / "osv5m"
    source_dir = tmp_path / "source"
    destination = tmp_path / "review"
    source_dir.mkdir()
    records = []
    rows = []

    for image_id in image_ids:
        relative_path = f"images/test/{image_id}.jpg"
        image_path = image_root / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(
            np.full((100, 200, 3), 170, dtype=np.uint8)
        ).save(image_path)
        rows.append({"id": image_id, "image_path": relative_path})
        records.append({
            "image_id": image_id,
            "detections": [
                {"xyxy": [10, 90, 35, 99], "is_metatext": True},
                {"xyxy": [40, 91, 65, 99], "is_metatext": False},
            ],
        })

    (source_dir / "ocr_text.json").write_text(
        json.dumps(records), encoding="utf-8"
    )
    monkeypatch.setattr(C, "OSV5M", image_root)
    monkeypatch.setattr(
        pd, "read_parquet", lambda path: pd.DataFrame(rows)
    )

    result = compare_images(source_dir, destination, image_ids, 3, 0.03)

    assert len(result) == 2
    assert all(len(record["label_changes"]) == 1 for record in result)
    assert all(
        record["label_changes"][0]["to"] == "metatext"
        for record in result
    )
    for image_id in image_ids:
        assert (destination / f"{image_id}_comparison.png").is_file()
    assert (destination / "comparison_sheet.png").is_file()
    assert (destination / "label_refinement_report.json").is_file()



def test_text_only_mode_does_not_create_random_controls():
    """
    Input:
        None: Synthetic RGB image with one detected scene-text box.
    Output:
        result: Text masking works without generating a random variant.
    """
    image = np.full((64, 96, 3), 255, dtype=np.uint8)
    detections = [
        {"xyxy": [12, 20, 34, 30], "is_metatext": False},
    ]

    result = crop_and_mask_variants(
        image,
        detections,
        generate_random=False,
    )

    assert result["text_mask_pixels"] > 0
    assert result["random_masked"] is None
    assert result["random_mask_pixels"] is None
    assert result["random_mask_complete"] is None
    assert result["random_mask_boxes_xyxy"] == []
    assert np.all(result["text_removed"][22, 14] == 0)
    assert np.all(image[22, 14] == 255)


def test_large_box_near_metatext_demotes_entire_image():
    """
    Input:
        None: A top metadata box adjacent to a tall scene-text box.
    Output:
        result: Both boxes become scene text and neither is cropped.
    """
    image = np.full((100, 200, 3), 200, dtype=np.uint8)
    detections = [
        detection([120, 0, 175, 8], True),
        detection([100, 5, 190, 70], False),
    ]

    result = crop_and_mask_variants(
        image,
        detections,
        mask_padding=0,
        generate_random=False,
    )

    assert result["crop_xyxy"] == [0, 0, 200, 100]
    assert all(
        not item["is_metatext"] for item in result["refined_detections"]
    )
    assert result["text_mask_pixels"] > 0
    assert np.all(result["text_removed"][50, 150] == 0)
    assert len(result["label_changes"]) == 1
    assert result["label_changes"][0]["reason"] == (
        "metatext_box_outside_top_bottom_30_percent"
    )


def test_initial_metatext_outside_edge_region_demotes_all_boxes():
    """
    Input:
        None: Two original metatext boxes, one too tall for the edge region.
    Output:
        result: Every OCR box becomes scene text without cropping.
    """
    from g07.masking import refine_metatext_labels

    detections = [
        detection([10, 0, 40, 45], True),
        detection([120, 93, 150, 99], True),
    ]

    refined, changes = refine_metatext_labels(detections, 200, 100)

    assert all(not item["is_metatext"] for item in refined)
    assert len(changes) == 2
    assert all(
        item["reason"] == "metatext_box_outside_top_bottom_30_percent"
        for item in changes
    )


def test_metatext_boxes_fully_in_edge_regions_are_preserved():
    """
    Input:
        None: OCR boxes contained in the first and last 30% of image height.
    Output:
        result: Both boxes retain their metatext classification.
    """
    from g07.masking import refine_metatext_labels

    detections = [
        detection([10, 0, 40, 30], True),
        detection([120, 70, 150, 100], True),
    ]

    refined, changes = refine_metatext_labels(detections, 200, 100)

    assert all(item["is_metatext"] for item in refined)
    assert changes == []


def test_random_boxes_fallback_allows_recipient_text_overlap():
    """
    Input:
        None: Full-image donor mask and a recipient containing OCR text.
    Output:
        result: Valid mask with explicit overlap fallback after 100 attempts.
    """
    from scripts.apply_ocr_masks import random_boxes_from_donor

    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    donor = {
        "id": "donor",
        "operation": "boxes",
        "width": 60,
        "height": 40,
        "scene_mask_boxes_xyxy": [[0, 0, 60, 40]],
    }
    recipient_ocr = [{"xyxy": [10, 10, 20, 20]}]

    variant, boxes, fallback = random_boxes_from_donor(
        image, donor, recipient_ocr, seed=42, attempts=100
    )

    assert boxes == [[0, 0, 60, 40]]
    assert fallback is True
    assert np.all(variant == 0)


def test_random_boxes_prefer_ocr_free_placement():
    """
    Input:
        None: A small donor mask and a recipient without OCR detections.
    Output:
        result: Complete random placement without overlap fallback.
    """
    from scripts.apply_ocr_masks import random_boxes_from_donor

    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    donor = {
        "id": "donor",
        "operation": "boxes",
        "width": 60,
        "height": 40,
        "scene_mask_boxes_xyxy": [[5, 5, 15, 15]],
    }

    variant, boxes, fallback = random_boxes_from_donor(
        image, donor, [], seed=42, attempts=100
    )

    assert fallback is False
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    assert (x1 - x0, y1 - y0) == (10, 10)
    assert np.all(variant[y0:y1, x0:x1] == 0)


def test_random_crop_fallback_when_text_cannot_be_preserved():
    """
    Input:
        None: Metadata crop and a recipient with OCR spanning its height.
    Output:
        result: Valid crop with recorded OCR-overlap fallback.
    """
    from scripts.apply_ocr_masks import random_crop_from_donor

    image = np.full((100, 80, 3), 255, dtype=np.uint8)
    donor = {"height": 100, "crop_xyxy": [0, 20, 80, 100]}
    recipient_ocr = [{"xyxy": [0, 0, 80, 100]}]

    variant, crop, fallback = random_crop_from_donor(
        image, donor, recipient_ocr, seed=42
    )

    assert variant.shape == (80, 80, 3)
    assert crop[3] - crop[1] == 80
    assert fallback is True


def test_random_assignment_retries_incompatible_recipient(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Temporary image and output directories.
        monkeypatch: Replaces the OSV5M root with test images.
    Output:
        result: Incompatible recipient remains available for later donors.
    """
    from scripts.apply_ocr_masks import create_random_control

    image_root = tmp_path / "images"
    image_root.mkdir()
    for image_id in ("donor", "recipient_a", "recipient_b"):
        Image.fromarray(
            np.full((40, 60, 3), 255, dtype=np.uint8)
        ).save(image_root / f"{image_id}.jpg")
    monkeypatch.setattr(C, "OSV5M", image_root)
    frame = pd.DataFrame([
        {"id": image_id, "image_path": f"{image_id}.jpg"}
        for image_id in ("donor", "recipient_a", "recipient_b")
    ])
    donors = [{
        "id": "donor",
        "operation": "boxes",
        "width": 60,
        "height": 40,
        "scene_mask_boxes_xyxy": [[0, 0, 60, 40]],
    }]

    assignments = create_random_control(
        frame, {}, donors, tmp_path / "output", "random_mask_all_text", 42
    )

    assert len(assignments) == 1
    recipient_id, assignment = next(iter(assignments.items()))
    assert recipient_id != "donor"
    assert assignment["overlaps_recipient_text"] is False
    assert (tmp_path / "output" / "random_mask_all_text" /
            f"{recipient_id}.jpg").is_file()
