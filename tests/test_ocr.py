"""Tests for OCR conversion into the J1 contract."""

import numpy as np

from g07.interfaces import load_boxes, save_boxes
from g07.ocr import detect_text, detection_fraction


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
