"""Check smoke-test grouping using the final refined OCR labels."""

import json

import numpy as np
import pandas as pd
from PIL import Image

import g07.constants as C
from scripts.run_masking_smoke_40 import classify_detections
from scripts.run_masking_smoke_40 import select_images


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
    # Preserve one independently mixed case by using an additional nearby
    # metatext/scene group and a distant standalone scene group.
    records.append((
        "both",
        [
            {"xyxy": [60, 78, 80, 85], "is_metatext": True},
            {"xyxy": [65, 88, 85, 94], "is_metatext": False},
            {"xyxy": [5, 5, 20, 15], "is_metatext": False},
        ],
        "both",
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
        "both": "both",
        "no_text": "empty",
    }
    assert classify_detections(selected["metatext_only"][0][1]["detections"]) == "both"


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
    assert len(selected) == 4
    assert (source_dir / "ocr_text.json").read_text(encoding="utf-8") == original
