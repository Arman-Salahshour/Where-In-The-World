"""Tests for four-run OCR MLP training and reproducible data alignment."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.train_ocr_baselines import load_labels, make_validation_split, parse_args, run


@pytest.fixture(autouse=True)
def emulate_parquet_when_pyarrow_is_unavailable(monkeypatch):
    """
    Input:
        monkeypatch: Test-only replacement of parquet operations.
    Output:
        result: Allows isolated tests to run without optional parquet drivers.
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


def write_bank(directory, name, ids, vectors):
    """
    Input:
        directory: Embedding output root.
        name: Embedding bank name.
        ids: Image identifiers.
        vectors: Synthetic embedding matrix.
    Output:
        result: Writes a compatible embedding NPZ bank.
    """
    target = directory / name
    target.mkdir(parents=True, exist_ok=True)
    np.savez(target / "00000.npz", ids=np.array(ids), embeddings=vectors)


def test_split_reproducible_and_preserves_country_training_examples():
    """
    Input:
        None: Synthetic image IDs and labels.
    Output:
        result: Validates deterministic split and country coverage.
    """
    ids = [f"image_{index}" for index in range(100)]
    countries = ["NO"] * 60 + ["BE"] * 39 + ["IS"]
    left = make_validation_split(ids, countries, 0.1, 42)
    right = make_validation_split(ids, countries, 0.1, 42)
    assert np.array_equal(left, right)
    assert left.sum() == 10
    assert not left[-1]
    for country in set(countries):
        assert any(not left[index] for index, value in enumerate(countries) if value == country)


def test_labels_align_by_id_not_parquet_row_order(tmp_path):
    """
    Input:
        tmp_path: Temporary metadata parquet.
    Output:
        result: IDs control label ordering and missing IDs fail.
    """
    path = tmp_path / "splits.parquet"
    pd.DataFrame(
        {
            "id": ["2", "1"],
            "country": ["BE", "NO"],
            "latitude": [50.0, 60.0],
            "longitude": [4.0, 10.0],
        }
    ).to_parquet(path, index=False)
    aligned = load_labels(path, ["1", "2"])
    assert aligned["country"].tolist() == ["NO", "BE"]
    with pytest.raises(ValueError, match="differ"):
        load_labels(path, ["1", "3"])


def test_run_writes_four_compatible_checkpoints(tmp_path):
    """
    Input:
        tmp_path: Small complete synthetic OCR embedding dataset.
    Output:
        result: Four trained models, shared split, and validated checkpoint metadata.
    """
    source_dir = tmp_path / "source"
    embedding_dir = tmp_path / "embeddings"
    output_dir = tmp_path / "models"
    source_dir.mkdir()
    embedding_dir.mkdir()
    ids = [str(index) for index in range(20)]
    rng = np.random.default_rng(10)
    originals = rng.normal(size=(20, 6)).astype(np.float16)
    modified = originals.copy()
    modified[:5] += np.float16(0.5)

    pd.DataFrame(
        {
            "id": ids,
            "country": ["NO", "BE"] * 10,
            "latitude": np.linspace(45, 60, 20),
            "longitude": np.linspace(3, 15, 20),
        }
    ).to_parquet(source_dir / "splits.parquet", index=False)
    pd.DataFrame(
        {
            "id": ids,
            "original": ["original"] * 20,
            "all_text_removed": ["masked_images"] * 5 + ["original"] * 15,
        }
    ).to_parquet(embedding_dir / "assignments.parquet", index=False)
    write_bank(embedding_dir, "original", ids, originals)
    write_bank(embedding_dir, "masked_images", ids[:5], modified[:5])

    args = parse_args(
        [
            "--embedding-dir",
            str(embedding_dir),
            "--source-dir",
            str(source_dir),
            "--output-dir",
            str(output_dir),
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--patience",
            "2",
        ]
    )
    run(args)

    split = pd.read_parquet(output_dir / "train_val_split.parquet")
    assert len(split) == 20
    assert (split["split"] == "val").sum() == 2
    metrics = pd.read_csv(output_dir / "validation_metrics.csv")
    assert len(metrics) == 4
    assert set(metrics["model"]) == {"country", "coordinate"}
    assert set(metrics["condition"]) == {"original", "all_text_removed"}
    for model_type in ("country", "coordinate"):
        for condition in ("original", "all_text_removed"):
            path = output_dir / f"{model_type}_{condition}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["input_dim"] == 6
            assert checkpoint["training_condition"] == condition
            assert "state_dict" in checkpoint
            if model_type == "country":
                assert checkpoint["countries"] == ["BE", "NO"]
            else:
                assert checkpoint["coordinate_scale"] == [90.0, 180.0]

    config = json.loads((output_dir / "training_config.json").read_text())
    assert config["n_images"] == 20
    with pytest.raises(FileExistsError, match="Checkpoint exists"):
        run(args)


def test_invalid_cli_validation_fraction():
    """
    Input:
        None: Invalid validation fraction in CLI arguments.
    Output:
        result: Argument validation rejects impossible values.
    """
    with pytest.raises(SystemExit):
        parse_args(["--validation-fraction", "1.0"])
