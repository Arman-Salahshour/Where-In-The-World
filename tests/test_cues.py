"""Converting Grounding DINO detections to J1 boxes (no model needed)."""

import torch

from g07.explain.cues import phrase_to_label
from g07.explain.cues import results_to_boxes


def test_phrases_map_to_j1_labels_and_partial_phrases_are_dropped():
    assert phrase_to_label("license plate") == "license_plate"
    assert phrase_to_label("sign pole") == "sign"
    assert phrase_to_label("vegetation") == "vegetation"
    assert phrase_to_label("road") is None
    assert phrase_to_label("plate") is None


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
