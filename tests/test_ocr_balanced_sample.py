"""No downloads or EasyOCR weights needed for these sampling tests."""

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_ocr_sample.py"


def load_sampler():
    spec = importlib.util.spec_from_file_location("make_ocr_sample", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeReader:
    def readtext(self, image, detail=1):
        if image[0, 0, 0]:
            return [([[0, 0], [2, 0], [2, 2], [0, 2]], "SIGN", 0.9)]
        return []


def test_quota_and_boxes():
    sampler = load_sampler()
    # More negatives than positives, so negative reservoir must be trimmed.
    rows = [{"id": str(i), "text": i % 4 == 0} for i in range(60)]

    def read(row):
        return np.full((8, 8, 3), int(row["text"]), dtype=np.uint8)

    selected, stats = sampler.collect_balanced(rows, read, FakeReader(), 5, 5, 0.3, 42)
    assert stats["targets_met"]
    assert stats["selected_with_text"] == stats["selected_without_text"] == 5
    assert stats["detected_without_text"] > 5
    assert len({row["id"] for row, item in selected}) == 10
    assert all(bool(item.boxes) == row["text"] for row, item in selected)
    again, _ = sampler.collect_balanced(rows, read, FakeReader(), 5, 5, 0.3, 42)
    assert [r["id"] for r, _ in selected] == [r["id"] for r, _ in again]


def test_exhausted_pool():
    sampler = load_sampler()
    rows = [{"id": str(i), "text": False} for i in range(6)]
    selected, stats = sampler.collect_balanced(
        rows, lambda _: np.zeros((8, 8, 3), dtype=np.uint8), FakeReader(), 2, 3, 0.3, 42
    )
    assert not stats["targets_met"]
    assert stats["selected_with_text"] == 0
    assert stats["selected_without_text"] == 3
    assert len(selected) == 3
