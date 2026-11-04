"""End-to-end visual-review tests using local images and OCR annotations."""

import json

import numpy as np
import pandas as pd
from PIL import Image

import g07.constants as C
from scripts.review_metatext_refinement import compare_images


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
