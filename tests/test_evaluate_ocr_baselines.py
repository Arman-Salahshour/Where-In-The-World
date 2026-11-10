"""Regression tests for five-condition OCR baseline evaluation."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.evaluate_ocr_baselines import (
    compare_conditions,
    evaluate_run,
    load_checkpoint,
    load_test_metadata,
    parse_args,
)

from g07.models.baselines import MLP


@pytest.fixture(autouse=True)
def emulate_parquet_when_pyarrow_is_unavailable(monkeypatch):
    """
    Input:
        monkeypatch: Pytest patching helper.
    Output:
        result: Enables testing without an optional parquet engine.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        monkeypatch.setattr(pd, "read_parquet", lambda path: pd.read_pickle(path))
        monkeypatch.setattr(
            pd.DataFrame,
            "to_parquet",
            lambda frame, path, index=False: frame.to_pickle(path),
        )


def write_bank(directory, bank, ids, vectors):
    """
    Input:
        directory: Synthetic embedding directory.
        bank: Name of embedding bank.
        ids: Image IDs in the bank.
        vectors: Feature matrix.
    Output:
        result: NPZ embedding shard.
    """
    folder = directory / bank
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "00000.npz", ids=np.asarray(ids), embeddings=vectors)


def save_checkpoint(directory, model_type, condition, input_dim):
    """
    Input:
        directory: Synthetic model directory.
        model_type: Country or coordinate.
        condition: Original or all_text_removed.
        input_dim: GeoCLIP embedding width.
    Output:
        result: Model checkpoint matching the training script schema.
    """
    output_dim = 2
    torch.manual_seed(3)
    model = MLP(input_dim, output_dim)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "model_type": model_type,
            "training_condition": condition,
            "countries": ["BE", "NO"] if model_type == "country" else None,
            "coordinate_scale": [90.0, 180.0] if model_type == "coordinate" else None,
        },
        directory / f"{model_type}_{condition}.pt",
    )


def test_test_labels_are_matched_by_id(tmp_path):
    """
    Input:
        tmp_path: Temporary test labels.
    Output:
        result: Labels match IDs and OCR groups come from the image paths.
    """
    path = tmp_path / "splits.parquet"
    pd.DataFrame(
        {
            "id": ["2", "1"],
            "country": ["NO", "BE"],
            "latitude": [60.0, 50.0],
            "longitude": [10.0, 4.0],
            "image_path": ["images/test/no_text/2.jpg", "images/test/text/1.jpg"],
        }
    ).to_parquet(path, index=False)
    frame = load_test_metadata(path, ["1", "2"])
    assert frame["country"].tolist() == ["BE", "NO"]
    assert frame["ocr_group"].tolist() == ["text", "no_text"]
    with pytest.raises(ValueError, match="differ"):
        load_test_metadata(path, ["1", "3"])


def test_checkpoint_rejects_wrong_training_condition(tmp_path):
    """
    Input:
        tmp_path: Checkpoint location.
    Output:
        result: Checkpoint metadata prevents evaluating the wrong model.
    """
    save_checkpoint(tmp_path, "country", "original", 6)
    path = tmp_path / "country_original.pt"
    with pytest.raises(ValueError, match="training condition"):
        load_checkpoint(path, "country", "all_text_removed", 6)
    with pytest.raises(ValueError, match="dimension"):
        load_checkpoint(path, "country", "original", 5)


def test_full_evaluation_produces_twenty_prediction_sets(tmp_path):
    """
    Input:
        tmp_path: Synthetic five-condition test embeddings and four checkpoints.
    Output:
        result: Complete reproducible evaluation with paired comparisons.
    """
    embedding_dir = tmp_path / "embeddings"
    source_dir = tmp_path / "source"
    model_dir = tmp_path / "models"
    output_dir = tmp_path / "evaluation"
    for folder in (embedding_dir, source_dir, model_dir):
        folder.mkdir()

    ids = [str(index) for index in range(10)]
    rng = np.random.default_rng(11)
    original = rng.normal(size=(10, 6)).astype(np.float16)
    modified = (original[:2] + np.float16(0.2)).astype(np.float16)
    random_meta = (original[4:6] - np.float16(0.1)).astype(np.float16)
    random_all = (original[6:8] + np.float16(0.3)).astype(np.float16)
    write_bank(embedding_dir, "original", ids, original)
    write_bank(embedding_dir, "masked_images", ids[:2], modified)
    write_bank(embedding_dir, "random_mask_metadata", ids[4:6], random_meta)
    write_bank(embedding_dir, "random_mask_all_text", ids[6:8], random_all)

    assignments = pd.DataFrame(
        {
            "id": ids,
            "experiment_1_original": ["original"] * 10,
            "experiment_2_metadata_removed": ["masked_images"] + ["original"] * 9,
            "experiment_3_all_text_removed": ["masked_images"] * 2 + ["original"] * 8,
            "experiment_4_random_metadata": ["original"] * 4
            + ["random_mask_metadata"] * 2
            + ["original"] * 4,
            "experiment_5_random_all_text": ["original"] * 6
            + ["random_mask_all_text"] * 2
            + ["original"] * 2,
        }
    )
    assignments.to_parquet(embedding_dir / "assignments.parquet", index=False)
    pd.DataFrame(
        {
            "id": ids[::-1],
            "image_path": [
                f"images/test/{'text' if int(image_id) < 2 else 'no_text'}/{image_id}.jpg"
                for image_id in ids[::-1]
            ],
            "country": ["BE" if int(image_id) % 2 else "NO" for image_id in ids[::-1]],
            "latitude": np.linspace(40.0, 60.0, 10),
            "longitude": np.linspace(0.0, 20.0, 10),
        }
    ).to_parquet(source_dir / "splits.parquet", index=False)
    for model_type in ("country", "coordinate"):
        for condition in ("original", "all_text_removed"):
            save_checkpoint(model_dir, model_type, condition, 6)

    args = parse_args(
        [
            "--embedding-dir",
            str(embedding_dir),
            "--source-dir",
            str(source_dir),
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(output_dir),
        ]
    )
    evaluate_run(args)

    prediction_files = list(output_dir.glob("*/*/experiment_*.parquet"))
    assert len(prediction_files) == 20
    frame = pd.read_parquet(
        output_dir / "country" / "original" / "experiment_3_all_text_removed.parquet"
    )
    assert frame["id"].tolist() == ids
    assert frame["is_modified"].sum() == 2
    assert frame["ocr_group"].value_counts().to_dict() == {"no_text": 8, "text": 2}
    metrics = pd.read_csv(output_dir / "metrics.csv")
    paired = pd.read_csv(output_dir / "paired_comparisons.csv")
    assert len(metrics) > 20
    assert set(metrics["model"]) == {"country", "coordinate"}
    assert len(paired) > 0
    assert set(paired["left_condition"]) >= {
        "experiment_2_metadata_removed",
        "experiment_3_all_text_removed",
    }
    config = json.loads((output_dir / "evaluation_config.json").read_text())
    assert config["n_images"] == 10
    with pytest.raises(FileExistsError, match="not empty"):
        evaluate_run(args)


def test_comparison_uses_paired_image_ids():
    """
    Input:
        None: Synthetic predictions with reversed image order.
    Output:
        result: Comparison matches on IDs rather than positional row order.
    """
    base = pd.DataFrame(
        {
            "id": ["a", "b"],
            "country_correct": [1.0, 0.0],
            "ocr_group": ["text", "no_text"],
        }
    )
    changed = pd.DataFrame(
        {
            "id": ["b", "a"],
            "country_correct": [1.0, 0.0],
            "ocr_group": ["no_text", "text"],
        }
    )
    conditions = {
        condition: base.copy()
        for condition in (
            "experiment_1_original",
            "experiment_2_metadata_removed",
            "experiment_3_all_text_removed",
            "experiment_4_random_metadata",
            "experiment_5_random_all_text",
        )
    }
    conditions["experiment_2_metadata_removed"] = changed
    comparisons = compare_conditions(conditions, "country", "original")
    target = [
        row
        for row in comparisons
        if row["left_condition"] == "experiment_2_metadata_removed"
        and row["right_condition"] == "experiment_1_original"
        and row["subgroup"] == "text"
    ]
    assert len(target) == 1
    assert target[0]["mean_delta"] == -1.0
