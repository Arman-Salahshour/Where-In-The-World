"""Evaluate four trained OCR MLP baselines on five test embedding conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from g07.location.metrics import evaluate_predictions
from g07.interfaces import EmbeddingSet
from g07.models.baselines import CoordinatePredictor
from g07.models.baselines import CountryPredictor
from g07.models.baselines import MLP
from g07.models.baseline_training import COORD_SCALE
from g07.location.sphere import haversine_km

if __package__:
    from scripts.embed_masked_images import TEST_CONDITIONS
    from scripts.embed_masked_images import load_condition_embeddings
else:
    from embed_masked_images import TEST_CONDITIONS
    from embed_masked_images import load_condition_embeddings

TRAIN_CONDITIONS = ("original", "all_text_removed")
MODEL_TYPES = ("country", "coordinate")
DISTANCE_THRESHOLDS_KM = (1, 25, 200, 750, 2500)
CONDITION_LABELS = {
    "experiment_1_original": "E1_original",
    "experiment_2_metadata_removed": "E2_metadata_removed",
    "experiment_3_all_text_removed": "E3_all_text_removed",
    "experiment_4_random_metadata": "E4_random_metadata",
    "experiment_5_random_all_text": "E5_random_all_text",
}
COMPARISONS = (
    ("experiment_2_metadata_removed", "experiment_1_original"),
    ("experiment_3_all_text_removed", "experiment_1_original"),
    ("experiment_4_random_metadata", "experiment_1_original"),
    ("experiment_5_random_all_text", "experiment_1_original"),
    ("experiment_2_metadata_removed", "experiment_4_random_metadata"),
    ("experiment_3_all_text_removed", "experiment_5_random_all_text"),
)


def load_test_metadata(path, ids):
    """
    Input:
        path: Path to the OCR test splits.parquet.
        ids: Image IDs in embedding order.
    Output:
        frame: Test labels aligned exactly by image ID.
    """
    frame = pd.read_parquet(path).copy()
    required = {"id", "image_path", "country", "latitude", "longitude"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Test metadata missing columns: {sorted(missing)}")
    frame["id"] = frame["id"].astype(str)
    if frame["id"].duplicated().any() or len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs in test metadata or embedding assignments")
    if set(frame["id"]) != set(ids):
        raise ValueError("Test metadata and embedding IDs differ")
    frame = frame.set_index("id").loc[ids].reset_index()
    frame["country"] = frame["country"].fillna("").astype(str)
    frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
    frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")
    source_category = frame["image_path"].astype(str).map(
        lambda name: Path(name).parent.name
    )
    if not source_category.isin({"text", "no_text"}).all():
        raise ValueError("Expected test image paths under text/ or no_text/")
    frame["ocr_group"] = source_category
    return frame


def load_checkpoint(path, model_type, training_condition, input_dim):
    """
    Input:
        path: Checkpoint created by train_ocr_baselines.py.
        model_type: Country or coordinate.
        training_condition: Original or all_text_removed.
        input_dim: Width of the loaded test embeddings.
    Output:
        predictor: Restored country or coordinate predictor.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != model_type:
        raise ValueError(f"Unexpected model type in {path}")
    if checkpoint.get("training_condition") != training_condition:
        raise ValueError(f"Unexpected training condition in {path}")
    if checkpoint.get("input_dim") != input_dim:
        raise ValueError(f"Embedding dimension differs from checkpoint {path}")

    if model_type == "country":
        countries = checkpoint.get("countries")
        if not isinstance(countries, list) or len(countries) != len(set(countries)):
            raise ValueError(f"Invalid country mapping in {path}")
        if not countries:
            raise ValueError(f"Empty country mapping in {path}")
        model = MLP(input_dim, len(countries))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return CountryPredictor(model, countries)

    if model_type == "coordinate":
        saved_scale = checkpoint.get("coordinate_scale")
        if saved_scale is None or not np.allclose(saved_scale, COORD_SCALE):
            raise ValueError(f"Unsupported coordinate scaling in {path}")
        model = MLP(input_dim, 2)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return CoordinatePredictor(model)

    raise ValueError(f"Unsupported model type: {model_type}")


def make_embedding_set(ids, features, labels):
    """
    Input:
        ids: IDs in feature order.
        features: Frozen GeoCLIP embedding matrix.
        labels: ID-aligned test metadata.
    Output:
        dataset: Evaluation-compatible EmbeddingSet.
    """
    if not np.isfinite(features).all():
        raise ValueError("Test embeddings contain nonfinite values")
    return EmbeddingSet(
        ids=ids,
        embeddings=features,
        lat=labels["latitude"].to_numpy(dtype=np.float32),
        lon=labels["longitude"].to_numpy(dtype=np.float32),
        country=labels["country"].tolist(),
        split=["test"] * len(ids),
    )


def build_prediction_frame(dataset, predictions, labels, model_type, assigned_banks):
    """
    Input:
        dataset: Test embeddings and geolocation targets.
        predictions: Existing predictor output in dataset ID order.
        labels: Aligned OCR test metadata.
        model_type: Country or coordinate.
        assigned_banks: Assigned embedding banks aligned with dataset.
    Output:
        frame: Per-image predictions, errors, and OCR groups.
    """
    if [item.image_id for item in predictions] != dataset.ids:
        raise ValueError("Predicted image IDs are not aligned with test embeddings")
    frame = labels[["id", "ocr_group", "country", "latitude", "longitude"]].copy()
    frame["embedding_bank"] = list(assigned_banks)
    frame["is_modified"] = frame["embedding_bank"] != "original"
    frame["pred_country"] = ""
    frame["confidence"] = np.nan
    frame["country_correct"] = np.nan
    frame["pred_latitude"] = np.nan
    frame["pred_longitude"] = np.nan
    frame["haversine_km"] = np.nan

    if model_type == "country":
        predicted_countries = [max(pred.country_probs, key=pred.country_probs.get) for pred in predictions]
        frame["pred_country"] = predicted_countries
        frame["confidence"] = [max(pred.country_probs.values()) for pred in predictions]
        valid = frame["country"] != ""
        frame.loc[valid, "country_correct"] = (
            frame.loc[valid, "country"].to_numpy()
            == np.asarray(predicted_countries)[valid.to_numpy()]
        ).astype(float)
    elif model_type == "coordinate":
        coords = np.asarray([pred.point for pred in predictions], dtype=np.float64)
        if coords.shape != (len(dataset), 2):
            raise ValueError("Coordinate predictions must be (N, 2)")
        frame["pred_latitude"] = coords[:, 0]
        frame["pred_longitude"] = coords[:, 1]
        true_coords = frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        valid = np.isfinite(true_coords).all(axis=1)
        valid &= (np.abs(true_coords[:, 0]) <= 90) & (np.abs(true_coords[:, 1]) <= 180)
        if valid.any():
            frame.loc[valid, "haversine_km"] = haversine_km(
                true_coords[valid], coords[valid]
            )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return frame


def summarize_predictions(frame, model_type, train_condition, test_condition):
    """
    Input:
        frame: Per-image prediction dataframe.
        model_type: Country or coordinate.
        train_condition: Checkpoint training condition.
        test_condition: Test embedding condition.
    Output:
        rows: Long-form metrics for all images and OCR subgroups.
    """
    rows = []
    subsets = {
        "all": np.ones(len(frame), dtype=bool),
        "text": (frame["ocr_group"] == "text").to_numpy(),
        "no_text": (frame["ocr_group"] == "no_text").to_numpy(),
        "modified": frame["is_modified"].to_numpy(),
    }
    for subgroup, selection in subsets.items():
        if not selection.any():
            continue
        part = frame.loc[selection]
        metric_column = "country_correct" if model_type == "country" else "haversine_km"
        values = part[metric_column].dropna().to_numpy(dtype=np.float64)
        if len(values) == 0:
            continue
        metrics = {}
        if model_type == "country":
            metrics["country_accuracy"] = float(values.mean())
        else:
            metrics["haversine_km_mean"] = float(values.mean())
            metrics["haversine_km_median"] = float(np.median(values))
            for threshold in DISTANCE_THRESHOLDS_KM:
                metrics[f"accuracy_within_{threshold}_km"] = float(
                    (values <= threshold).mean()
                )
        for metric, value in metrics.items():
            rows.append({
                "model": model_type,
                "training_condition": train_condition,
                "test_condition": test_condition,
                "experiment": CONDITION_LABELS[test_condition],
                "subgroup": subgroup,
                "metric": metric,
                "value": value,
                "n": len(values),
            })
    return rows


def compare_conditions(predictions, model_type, training_condition):
    """
    Input:
        predictions: Test-condition-to-prediction-dataframe mapping.
        model_type: Country or coordinate.
        training_condition: Original or text-removed training condition.
    Output:
        rows: Paired mean score differences on identical image IDs.
    """
    rows = []
    value_column = "country_correct" if model_type == "country" else "haversine_km"
    for left, right in COMPARISONS:
        left_frame = predictions[left].set_index("id")
        right_frame = predictions[right].set_index("id")
        if set(left_frame.index) != set(right_frame.index):
            raise ValueError("Condition image IDs differ")
        right_frame = right_frame.loc[left_frame.index]
        valid = left_frame[value_column].notna() & right_frame[value_column].notna()
        for subgroup in ("all", "text", "no_text"):
            selected = valid.copy()
            if subgroup != "all":
                selected &= left_frame["ocr_group"] == subgroup
            if not selected.any():
                continue
            delta = (
                left_frame.loc[selected, value_column].to_numpy(dtype=np.float64)
                - right_frame.loc[selected, value_column].to_numpy(dtype=np.float64)
            )
            rows.append({
                "model": model_type,
                "training_condition": training_condition,
                "left_condition": left,
                "right_condition": right,
                "subgroup": subgroup,
                "metric": "country_accuracy_delta" if model_type == "country" else "mean_error_delta_km",
                "mean_delta": float(delta.mean()),
                "n": len(delta),
            })
    return rows


def evaluate_run(args):
    """
    Input:
        args: Evaluation paths and options.
    Output:
        result: 20 per-image prediction files, metrics and paired comparisons.
    """
    if not (args.embedding_dir / "assignments.parquet").is_file():
        raise FileNotFoundError("Missing test embedding assignments.parquet")
    if not (args.source_dir / "splits.parquet").is_file():
        raise FileNotFoundError("Missing test splits.parquet")
    assignments = pd.read_parquet(args.embedding_dir / "assignments.parquet")
    if not {"id", *TEST_CONDITIONS}.issubset(assignments.columns):
        raise ValueError("Test assignments must contain all five experiments")
    assignments["id"] = assignments["id"].astype(str)
    if assignments["id"].duplicated().any():
        raise ValueError("Duplicate IDs in test assignments")

    ids = assignments["id"].tolist()
    labels = load_test_metadata(args.source_dir / "splits.parquet", ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. Use --overwrite to replace."
        )

    # Step 1: Load and validate all four checkpoints before writing results.
    first_ids, first_embeddings = load_condition_embeddings(
        args.embedding_dir, "experiment_1_original"
    )
    if first_ids != ids:
        raise ValueError("Original embedding IDs differ from assignments")
    dim = first_embeddings.shape[1]
    models = {}
    for model_type in MODEL_TYPES:
        for training_condition in TRAIN_CONDITIONS:
            checkpoint = args.model_dir / f"{model_type}_{training_condition}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing trained model: {checkpoint}")
            models[(model_type, training_condition)] = load_checkpoint(
                checkpoint, model_type, training_condition, dim
            )

    # Step 2: Evaluate five test conditions against all four frozen MLPs.
    stored_predictions = {(model_type, condition): {} for model_type in MODEL_TYPES
                          for condition in TRAIN_CONDITIONS}
    metric_rows = []
    for test_condition in TEST_CONDITIONS:
        if test_condition == "experiment_1_original":
            features = first_embeddings
        else:
            condition_ids, features = load_condition_embeddings(
                args.embedding_dir, test_condition
            )
            if condition_ids != ids or features.shape != first_embeddings.shape:
                raise ValueError(f"Test embedding alignment differs: {test_condition}")
        dataset = make_embedding_set(ids, features, labels)
        banks = assignments[test_condition].tolist()
        for (model_type, training_condition), predictor in models.items():
            print(f"Evaluate {model_type}/{training_condition}/{test_condition}", flush=True)
            predictions = predictor.predict(features, ids)
            # Step 3: Use existing evaluation to validate predictions and metric conventions.
            existing_metrics, _ = evaluate_predictions(
                dataset, predictions, f"{model_type}_{training_condition}", "test"
            )
            frame = build_prediction_frame(dataset, predictions, labels, model_type, banks)
            folder = args.output_dir / model_type / training_condition
            folder.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(folder / f"{test_condition}.parquet", index=False)
            stored_predictions[(model_type, training_condition)][test_condition] = frame
            metric_rows.extend(
                summarize_predictions(frame, model_type, training_condition, test_condition)
            )
            print(
                f"  Existing evaluator: {[(item.metric, item.value) for item in existing_metrics]}",
                flush=True,
            )

    # Step 4: Compare paired image predictions, including OCR versus random controls.
    paired_rows = []
    for (model_type, training_condition), condition_frames in stored_predictions.items():
        paired_rows.extend(compare_conditions(condition_frames, model_type, training_condition))
    pd.DataFrame(metric_rows).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    settings = {
        "embedding_dir": str(args.embedding_dir),
        "source_dir": str(args.source_dir),
        "model_dir": str(args.model_dir),
        "n_images": len(ids),
        "model_types": list(MODEL_TYPES),
        "training_conditions": list(TRAIN_CONDITIONS),
        "test_conditions": list(TEST_CONDITIONS),
        "distance_thresholds_km": list(DISTANCE_THRESHOLDS_KM),
    }
    (args.output_dir / "evaluation_config.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print(f"Saved 20 prediction files and metrics to {args.output_dir}", flush=True)


def parse_args(argv=None):
    """
    Input:
        argv: Optional CLI arguments for testing.
    Output:
        args: Parsed evaluation configuration.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir", type=Path,
        default=Path("output/embeddings/ocr/ocr_test_18k/test"),
    )
    parser.add_argument(
        "--source-dir", type=Path,
        default=Path("output/ocr_test_18k/test"),
    )
    parser.add_argument(
        "--model-dir", type=Path,
        default=Path("output/models/ocr_baselines"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("output/evaluation/ocr_baselines"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main():
    """
    Input:
        None: Command-line parameters.
    Output:
        result: Evaluates four models on five test conditions.
    """
    evaluate_run(parse_args())


if __name__ == "__main__":
    main()
