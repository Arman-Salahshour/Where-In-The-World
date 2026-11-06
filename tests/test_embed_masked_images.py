"""Regression tests for reusable OCR experiment embedding banks."""

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scripts.embed_masked_images import embed_bank, load_condition_embeddings, load_rows

import g07.constants as C


class FakeEncoder(torch.nn.Module):
    """Small deterministic stand-in for the frozen GeoCLIP image encoder."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, images):
        return images.mean(dim=(2, 3)) * self.scale


def make_image(path, value):
    """
    Input:
        path: Output JPEG path.
        value: RGB pixel intensity.
    Output:
        result: Creates a synthetic image file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((30, 40, 3), value, dtype=np.uint8)).save(path)


def test_test_conditions_reuse_actual_metadata_embeddings(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Synthetic OCR manifest and image files.
        monkeypatch: Redirects source image and split paths.
    Output:
        result: Five experiments reference four unique embedding banks.
    """
    monkeypatch.setattr(C, "OSV5M", tmp_path / "originals")
    source = tmp_path / "ocr"
    source.mkdir()
    mask_dir = tmp_path / "masked"
    mask_dir.mkdir()
    rows = pd.DataFrame(
        {
            "id": ["meta", "scene", "empty"],
            "image_path": [
                "meta.jpg",
                "scene.jpg",
                "empty.jpg",
            ],
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: rows.copy())

    records = []
    for image_id in rows["id"]:
        original = C.OSV5M / f"{image_id}.jpg"
        make_image(original, 190)
        if image_id != "empty":
            masked = mask_dir / "masked_images" / f"{image_id}.jpg"
            make_image(masked, 100)
        else:
            masked = original
        random_meta = mask_dir / "random_mask_metadata" / f"{image_id}.jpg"
        random_all = mask_dir / "random_mask_all_text" / f"{image_id}.jpg"
        if image_id == "empty":
            make_image(random_meta, 80)
            make_image(random_all, 90)
        records.append(
            {
                "id": image_id,
                "experiment_1_original_path": str(original),
                "experiment_2_metadata_removed_path": str(
                    masked if image_id == "meta" else original
                ),
                "experiment_3_all_text_removed_path": str(masked),
                "experiment_4_random_metadata_path": str(
                    random_meta if image_id == "empty" else original
                ),
                "experiment_5_random_all_text_path": str(
                    random_all if image_id == "empty" else original
                ),
            }
        )
    (mask_dir / "manifest.json").write_text(json.dumps(records), encoding="utf-8")
    assignments, banks = load_rows("test", source, mask_dir)
    assert len(assignments) == 3
    assert assignments.loc[0, "experiment_2_metadata_removed"] == "masked_images"
    assert assignments.loc[1, "experiment_2_metadata_removed"] == "original"
    assert assignments.loc[0, "experiment_3_all_text_removed"] == "masked_images"
    assert len(banks["original"]) == 3
    assert len(banks["masked_images"]) == 2
    assert len(banks["random_mask_metadata"]) == 1
    assert len(banks["random_mask_all_text"]) == 1


def test_training_masked_images_only_for_text_rows(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Two synthetic train images and one masking record.
        monkeypatch: Redirects OCR image paths and split table.
    Output:
        result: Nontext training images reuse original embeddings.
    """
    monkeypatch.setattr(C, "OSV5M", tmp_path / "images")
    source = tmp_path / "ocr"
    source.mkdir()
    mask_dir = tmp_path / "masked"
    mask_dir.mkdir()
    rows = pd.DataFrame({"id": ["1", "2"], "image_path": ["1.jpg", "2.jpg"]})
    monkeypatch.setattr(pd, "read_parquet", lambda _: rows.copy())
    (mask_dir / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "id": "1",
                    "text_removed_path": str(mask_dir / "text_removed" / "1.jpg"),
                }
            ]
        ),
        encoding="utf-8",
    )
    assignments, banks = load_rows("train", source, mask_dir)
    assert assignments["all_text_removed"].tolist() == ["masked_images", "original"]
    assert len(banks["original"]) == 2
    assert list(banks["masked_images"]) == ["1"]


def test_embed_bank_resumes_and_loads_conditions(tmp_path, monkeypatch):
    """
    Input:
        tmp_path: Three JPEGs and a synthetic embedding destination.
    Output:
        result: Saved chunks are reusable and condition views preserve ID order.
    """
    image_paths = {}
    for image_id, intensity in (("b", 80), ("a", 170), ("c", 225)):
        path = tmp_path / f"{image_id}.jpg"
        make_image(path, intensity)
        image_paths[image_id] = str(path)
    encoder = FakeEncoder().eval()
    destination = tmp_path / "embeddings"
    count = embed_bank(encoder, "original", image_paths, destination, 2, 2, 0)
    assert count == 3
    chunks = sorted((destination / "original").glob("*.npz"))
    assert len(chunks) == 2
    timestamps = [path.stat().st_mtime_ns for path in chunks]
    embed_bank(encoder, "original", image_paths, destination, 2, 2, 0)
    assert [path.stat().st_mtime_ns for path in chunks] == timestamps

    assignments = pd.DataFrame(
        {
            "id": ["b", "a", "c"],
            "experiment_1_original": ["original"] * 3,
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _: assignments)
    ids, embeddings = load_condition_embeddings(destination, "experiment_1_original")
    assert ids == ["b", "a", "c"]
    assert embeddings.shape == (3, 3)
    assert embeddings[1].mean() > embeddings[0].mean()
