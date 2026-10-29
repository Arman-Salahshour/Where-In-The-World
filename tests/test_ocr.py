
"""Tests for OCR conversion into the J1 contract."""

import numpy as np

from g07.interfaces import load_boxes, save_boxes
from g07.ocr import classify_ocr, detect_text, detection_fraction


class FakeReader:
    def readtext(self, image, detail=1):
        return [
            ([[10, 20], [30, 20], [30, 40], [10, 40]], "STOP", 0.9),
            ([[40, 40], [60, 40], [60, 60], [40, 60]], "NO", 0.1),
            ([[-10, 0], [5, 0], [5, 10], [-10, 10]], "EDGE", 0.8),
        ]


def test_detection_boxes_and_scores():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    item = detect_text(image, FakeReader(), "42", min_confidence=0.3)
    assert item.image_id == "42"
    assert len(item.boxes) == 2
    assert item.boxes[0].xyxy == (10, 20, 30, 40)
    assert item.boxes[0].score == 0.9
    assert item.boxes[0].label == "text"
    assert item.boxes[1].xyxy == (0, 0, 5, 10)


def test_j1_roundtrip(tmp_path):
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    item = detect_text(image, FakeReader(), "42")
    path = tmp_path / "boxes.json"
    save_boxes([item], path)
    assert load_boxes(path)[0].to_dict() == item.to_dict()


def test_fraction_includes_images_without_text():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    positive = detect_text(image, FakeReader(), "one")
    negative = detect_text(image, FakeReader(), "two", min_confidence=1.0)
    assert detection_fraction([positive, negative]) == 0.5
    assert detection_fraction([]) == 0.0


def test_detect_text_preserves_text_and_boxes():
    """
    Input:
        None: Uses a synthetic image and fake OCR reader.
    Output:
        None: Verifies recognized text, confidence, and coordinates.
    """
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    item, detections = detect_text(
        image,
        FakeReader(),
        "42",
        0.3,
        return_detections=True,
    )
    assert len(item.boxes) == 2
    assert [detection["text"] for detection in detections] == [
        "STOP",
        "EDGE",
    ]
    assert detections[0]["confidence"] == 0.9
    assert detections[1]["xyxy"] == [0, 0, 5, 10]


def test_classify_ocr_regions():
    """
    Input:
        None: Uses synthetic OCR detections.
    Output:
        None: Verifies metatext and scene-text classifications.
    """
    detections = [
        {"text": "TIME", "xyxy": [81, 0, 99, 8]},
        {"text": "SIGN", "xyxy": [35, 0, 65, 8]},
        {"text": "CREDIT", "xyxy": [12, 93, 88, 99]},
    ]
    category, flags = classify_ocr(detections, 100, 100)

    assert category == "text"
    assert flags == [True, False, True]
    assert classify_ocr(detections[:1], 100, 100)[0] == "metatext"
    assert classify_ocr([], 100, 100) == ("no_text", [])


def test_detect_text_keeps_legacy_return_type():
    """
    Input:
        None: Uses a synthetic image and fake OCR reader.
    Output:
        None: Verifies backward compatibility with ImageBoxes.
    """
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    item = detect_text(image, FakeReader(), "42")

    assert item.image_id == "42"
    assert len(item.boxes) == 2
