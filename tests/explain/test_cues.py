"""Cue boxes and stuff labels: DINO detections to J1 boxes, boxes to the 224 crop (no models)."""

import numpy as np
import torch

import g07.interfaces as I
from g07.explain.cues import (
    STUFF_LABELS,
    box_masks,
    crop_box,
    cue_regions,
    phrase_to_label,
    results_to_boxes,
    stuff_lookup,
)


def test_phrases_map_to_j1_labels_and_partial_phrases_are_dropped():
    assert phrase_to_label("license plate") == "license_plate"
    assert phrase_to_label("sign pole") == "sign"
    assert phrase_to_label("vegetation") == "vegetation"
    assert phrase_to_label("road") is None
    assert phrase_to_label("plate") is None
    # aliases of the A7 prompt
    assert phrase_to_label("traffic sign") == "sign"
    assert phrase_to_label("lane line") == "road_marking"
    assert phrase_to_label("street light") == "pole"
    assert phrase_to_label("car hood") == "car_meta"
    assert phrase_to_label("bollard") == "bollard"
    assert phrase_to_label("lane") is None


def test_results_become_valid_clipped_boxes():
    results = {
        "boxes": torch.tensor(
            [
                [10.0, 20.0, 50.0, 60.0],  # kept
                [-5.0, 0.0, 700.0, 30.0],  # clipped to the image
                [100.0, 100.0, 200.0, 200.0],  # partial phrase: dropped
                [300.0, 10.0, 300.0, 50.0],  # empty after clipping: dropped
            ]
        ),
        "scores": torch.tensor([0.8, 0.5, 0.6, 0.4]),
        "text_labels": ["sign", "vegetation", "road", "pole"],
        "labels": ["sign", "vegetation", "road", "pole"],
    }
    dropped = []
    item = results_to_boxes(results, 123, width=640, height=480, dropped=dropped)

    assert item.image_id == "123" and (item.width, item.height) == (640, 480)
    assert [b.label for b in item.boxes] == ["sign", "vegetation"]
    assert item.boxes[1].xyxy == (0.0, 0.0, 640.0, 30.0)
    assert all(b.source == "grounding_dino" for b in item.boxes)
    assert dropped == ["road"]


def test_older_transformers_without_text_labels():
    results = {
        "boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]]),
        "scores": torch.tensor([0.7]),
        "labels": ["pole"],
    }
    assert results_to_boxes(results, "a", 10, 10).boxes[0].label == "pole"


def test_crop_box_follows_resize_and_center_crop():
    # 896 x 448 -> resized to 448 x 224 -> crop starts at x = 112
    assert crop_box((224, 0, 672, 448), 896, 448) == (0.0, 0.0, 224.0, 224.0)
    assert crop_box((448, 224, 896, 448), 896, 448) == (112.0, 112.0, 224.0, 224.0)
    # left quarter of a landscape image is cut away by the crop
    assert crop_box((0, 0, 100, 448), 896, 448) is None
    # portrait: the crop starts at y = 112
    assert crop_box((0, 224, 448, 672), 448, 896) == (0.0, 0.0, 224.0, 224.0)


def test_box_masks_are_unions_per_label_in_crop_pixels():
    boxes = I.ImageBoxes(
        "a",
        896,
        448,
        [
            I.Box((224, 0, 252, 28), "sign", 0.9),
            I.Box((252, 0, 280, 28), "sign", 0.8),
            I.Box((0, 0, 50, 50), "pole", 0.7),  # outside the crop
        ],
    )
    masks = box_masks(boxes)
    assert set(masks) == {"sign"}
    assert masks["sign"].shape == (224, 224)
    assert masks["sign"][0:14, 0:28].all() and masks["sign"].sum() == 14 * 28


def test_stuff_lookup_uses_any_ade_synonym():
    id2label = {0: "wall", 1: "building, edifice", 2: "sky", 3: "earth, ground", 4: "car"}
    lookup = stuff_lookup(id2label)
    assert lookup.tolist() == [
        STUFF_LABELS.index("building"),
        STUFF_LABELS.index("building"),
        STUFF_LABELS.index("sky"),
        STUFF_LABELS.index("terrain"),
        -1,
    ]


def test_cue_regions_combine_boxes_and_present_stuff():
    boxes = I.ImageBoxes("a", 224, 224, [I.Box((0, 0, 14, 14), "sign", 0.9)])
    stuff = np.full((224, 224), -1, dtype=np.int8)
    stuff[:100] = STUFF_LABELS.index("sky")
    regions = cue_regions(boxes, stuff)
    assert set(regions) == {"sign", "sky"}
    assert regions["sky"].sum() == 100 * 224
