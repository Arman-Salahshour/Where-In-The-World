"""Tests for OCR sampling, overlay classification and resumable runs."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_ocr_sample.py"


def load_sampler():
    """Load the command-line sampler as a module."""
    spec = importlib.util.spec_from_file_location("make_ocr_sample", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeReader:
    """Produce scene text, corner overlays, or no text based on a pixel flag."""

    def readtext(self, image, detail=1):
        kind = int(image[0, 0, 0])
        if kind == 1:
            return [([[30, 30], [60, 30], [60, 40], [30, 40]], "ROAD", 0.9)]
        if kind == 2:
            return [([[90, 1], [99, 1], [99, 7], [90, 7]], "TIME", 0.9)]
        if kind == 3:
            return [
                ([[30, 30], [60, 30], [60, 40], [30, 40]], "ROAD", 0.9),
                ([[90, 1], [99, 1], [99, 7], [90, 7]], "TIME", 0.9),
            ]
        return []


def read_image(row):
    """Create a small deterministic image for the fake OCR reader."""
    return np.full((100, 100, 3), row["kind"], dtype=np.uint8)


def test_two_sampling_categories_and_saved_regions():
    sampler = load_sampler()
    rows = [{"id": str(index), "kind": index % 4} for index in range(80)]
    selected, stats = sampler.collect_balanced(rows, read_image, FakeReader(), 5, 5, 0.3, 42)
    assert stats["targets_met"]
    assert stats["selected_with_text"] == 5
    assert stats["selected_without_text"] == 5
    assert len(selected) == 10
    assert len({row["id"] for row, *_ in selected}) == 10
    assert all(category in {"text", "no_text"} for _, _, _, category in selected)
    assert all(
        detection["region_type"] in {"scene_text", "metatext"}
        for _, _, detections, _ in selected
        for detection in detections
    )
    image = read_image({"kind": 3})
    _, mixed_detections = sampler.detect_text(
        image, FakeReader(), "mixed", 0.3, return_detections=True
    )
    _, mixed_flags = sampler.classify_ocr(mixed_detections, 100)
    assert mixed_flags == [False, True]
    assert all(
        detection["text"] and len(detection["xyxy"]) == 4
        for _, _, detections, _ in selected
        for detection in detections
    )
    again, _ = sampler.collect_balanced(rows, read_image, FakeReader(), 5, 5, 0.3, 42)
    assert [row["id"] for row, *_ in selected] == [row["id"] for row, *_ in again]


def test_vertical_edge_classification():
    sampler = load_sampler()
    detections = [
        {"text": "timestamp", "xyxy": [85, 2, 98, 8]},
        {"text": "road sign", "xyxy": [35, 2, 65, 8]},
        {"text": "banner", "xyxy": [12, 92, 88, 98]},
        {"text": "middle", "xyxy": [40, 40, 55, 48]},
    ]
    category, flags = sampler.classify_ocr(detections, 100)
    assert category == "text"
    assert flags == [True, True, True, False]
    assert sampler.classify_ocr([], 100) == ("no_text", [])
    assert sampler.classify_ocr(detections[:1], 100)[0] == "metatext"


def test_resume_matches_uninterrupted_run(tmp_path):
    sampler = load_sampler()
    rows = [{"id": str(index), "kind": index % 4} for index in range(100)]
    key = {
        "dataset": "synthetic",
        "version": 2,
        "with_text": 40,
        "without_text": 40,
    }
    reference, _ = sampler.collect_balanced(
        rows,
        read_image,
        FakeReader(),
        40,
        40,
        0.3,
        42,
    )
    checkpoint_path = tmp_path / "checkpoint.pkl"
    calls = {"count": 0}

    def interrupted_read(row):
        calls["count"] += 1
        if calls["count"] == 31:
            raise KeyboardInterrupt()
        return read_image(row)

    with pytest.raises(KeyboardInterrupt):
        sampler.collect_balanced(
            rows,
            interrupted_read,
            FakeReader(),
            40,
            40,
            0.3,
            42,
            checkpoint_path=checkpoint_path,
            checkpoint_key=key,
        )
    assert checkpoint_path.exists()
    resumed, stats = sampler.collect_balanced(
        rows,
        read_image,
        FakeReader(),
        40,
        40,
        0.3,
        42,
        checkpoint_path=checkpoint_path,
        checkpoint_key=key,
        resume=True,
    )
    assert stats["candidates_examined"] == 100
    assert [row["id"] for row, *_ in resumed] == [row["id"] for row, *_ in reference]


def test_exhausted_pool():
    sampler = load_sampler()
    rows = [{"id": str(index), "kind": 0} for index in range(6)]
    selected, stats = sampler.collect_balanced(
        rows,
        read_image,
        FakeReader(),
        2,
        3,
        0.3,
        42,
    )
    assert not stats["targets_met"]
    assert stats["selected_with_text"] == 0
    assert stats["selected_without_text"] == 3
    assert len(selected) == 3
