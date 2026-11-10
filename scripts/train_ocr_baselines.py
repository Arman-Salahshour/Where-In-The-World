"""Train country and coordinate MLP baselines on original and text-removed OCR embeddings."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from g07.location.sphere import haversine_km
from g07.models.baseline_training import COORD_SCALE, train_model
from g07.models.baselines import MLP

if __package__:
    from scripts.embed_masked_images import load_condition_embeddings
else:
    from embed_masked_images import load_condition_embeddings

CONDITIONS = ("original", "all_text_removed")
MODELS = ("country", "coordinate")


def load_labels(path, ids):
    """
    Input:
        path: OCR training splits.parquet path.
        ids: Image IDs in embedding-assignment order.
    Output:
        labels: Metadata aligned to the ordered image IDs.
    """
    frame = pd.read_parquet(path)
    required = {"id", "country", "latitude", "longitude"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Training metadata missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["id"] = frame["id"].astype(str)
    if frame["id"].duplicated().any():
        raise ValueError("Duplicate image IDs in training metadata")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs in embedding assignments")
    if set(ids) != set(frame["id"]):
        raise ValueError("Training metadata and embedding ID sets differ")
    return frame.set_index("id").loc[ids].reset_index()


def make_validation_split(ids, countries, validation_fraction, seed):
    """
    Input:
        ids: Image IDs in the common training order.
        countries: Country codes aligned with image IDs.
        validation_fraction: Target fraction for validation.
        seed: Reproducible random seed.
    Output:
        is_validation: Boolean mask selecting a fixed validation subset.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if len(ids) != len(countries) or len(ids) != len(set(ids)):
        raise ValueError("IDs must be unique and aligned with country codes")

    rng = np.random.default_rng(seed)
    groups = {}
    for position, country in enumerate(countries):
        groups.setdefault(country, []).append(position)

    # Step 1: Select approximately the same validation share in each country.
    target = round(len(ids) * validation_fraction)
    allocations = {}
    shuffled_groups = {}
    for country, positions in groups.items():
        shuffled = np.asarray(positions, dtype=int)
        rng.shuffle(shuffled)
        shuffled_groups[country] = shuffled
        allocations[country] = min(int(len(positions) * validation_fraction), len(positions) - 1)

    # Step 2: Fill remaining validation slots without eliminating a country from training.
    capacity = sum(len(group) - 1 for group in shuffled_groups.values())
    target = min(target, capacity)
    if target == 0:
        raise ValueError("No eligible validation images")
    remaining = target - sum(allocations.values())
    candidates = []
    for country, positions in shuffled_groups.items():
        spare = len(positions) - 1 - allocations[country]
        fractional = len(positions) * validation_fraction - allocations[country]
        candidates.extend([(fractional, rng.random(), country)] * spare)
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, _, country in candidates[:remaining]:
        allocations[country] += 1
    is_validation = np.zeros(len(ids), dtype=bool)
    for country, shuffled in shuffled_groups.items():
        is_validation[shuffled[: allocations[country]]] = True
    return is_validation


def prepare_targets(labels, is_validation, model_type, countries):
    """
    Input:
        labels: Training metadata aligned to the embeddings.
        is_validation: Boolean validation mask.
        model_type: Either country or coordinate.
        countries: Fixed country class ordering.
    Output:
        selected: Valid labeled rows for the model type.
        targets: PyTorch targets for the existing training function.
    """
    if model_type == "country":
        country_to_index = {name: index for index, name in enumerate(countries)}
        selected = labels["country"].fillna("").astype(str).isin(country_to_index).to_numpy()
        indices = [country_to_index[name] for name in labels.loc[selected, "country"]]
        targets = torch.tensor(indices, dtype=torch.long)
    elif model_type == "coordinate":
        coords = labels[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        selected = np.isfinite(coords).all(axis=1)
        selected &= (np.abs(coords[:, 0]) <= 90) & (np.abs(coords[:, 1]) <= 180)
        targets = torch.tensor(coords[selected] / COORD_SCALE, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    train_mask = ~is_validation[selected]
    val_mask = is_validation[selected]
    if not train_mask.any() or not val_mask.any():
        raise ValueError(f"Missing train/validation rows for {model_type}")
    return selected, targets, train_mask, val_mask


def score_validation(model, features, targets, classification):
    """
    Input:
        model: Trained baseline MLP.
        features: Validation embeddings.
        targets: Validation targets in baseline training format.
        classification: True for country classification.
    Output:
        metrics: Dictionary with validation metrics.
    """
    model.eval()
    with torch.inference_mode():
        logits = model(torch.as_tensor(features, dtype=torch.float32))
        if classification:
            loss = torch.nn.functional.cross_entropy(logits, targets).item()
            accuracy = (logits.argmax(dim=1) == targets).float().mean().item()
            return {"val_loss": float(loss), "val_country_accuracy": float(accuracy)}
        prediction = torch.tanh(logits)
        loss = torch.nn.functional.mse_loss(prediction, targets).item()
        distances = haversine_km(
            targets.numpy() * COORD_SCALE,
            prediction.numpy() * COORD_SCALE,
        )
        return {
            "val_loss": float(loss),
            "val_haversine_km_mean": float(np.mean(distances)),
            "val_haversine_km_median": float(np.median(distances)),
        }


def train_condition(model_type, condition, embeddings, labels, is_validation, countries, args):
    """
    Input:
        model_type: Country or coordinate model.
        condition: Original or all_text_removed.
        embeddings: Float32 features aligned with labels.
        labels: Aligned metadata table.
        is_validation: Shared split mask.
        countries: Fixed country ordering.
        args: Training configuration.
    Output:
        checkpoint: Serializable model and metadata.
        metrics: Validation scores and train statistics.
    """
    classification = model_type == "country"
    selected, targets, train_mask, val_mask = prepare_targets(
        labels, is_validation, model_type, countries
    )
    features = embeddings[selected]
    input_dim = features.shape[1]
    output_dim = len(countries) if classification else 2

    # Step 2: Reset randomness per model so the two input conditions start identically.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = train_model(
        MLP(input_dim, output_dim),
        features[train_mask],
        targets[train_mask],
        epochs=args.epochs,
        learning_rate=args.lr,
        classification=classification,
        verbose=args.verbose,
        val=(features[val_mask], targets[val_mask]),
        log_every=args.log_every,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        early_stopping=True,
        patience=args.patience,
    )
    metrics = score_validation(model, features[val_mask], targets[val_mask], classification)
    metrics.update(
        {
            "model": model_type,
            "condition": condition,
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
            **model.train_info,
        }
    )
    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "model_type": model_type,
        "training_condition": condition,
        "seed": args.seed,
        "train_info": model.train_info,
        "countries": countries if classification else None,
        "coordinate_scale": COORD_SCALE.tolist() if not classification else None,
    }
    return checkpoint, metrics


def run(args):
    """
    Input:
        args: Validated command-line configuration.
    Output:
        result: Four checkpoints, fixed split, configuration and validation metrics.
    """
    args.output_dir.mkdir(parents=True, exist_ok=True)
    label_path = args.source_dir / "splits.parquet"
    assignment_path = args.embedding_dir / "assignments.parquet"
    if not label_path.is_file() or not assignment_path.is_file():
        raise FileNotFoundError("Missing splits.parquet or embedding assignments.parquet")

    # Step 1: Establish ID order and training/validation split once.
    ids, original_embeddings = load_condition_embeddings(args.embedding_dir, "original")
    labels = load_labels(label_path, ids)
    country_labels = labels["country"].fillna("").astype(str).tolist()
    validation = make_validation_split(ids, country_labels, args.validation_fraction, args.seed)
    countries = sorted({country for country in country_labels if country})
    if not countries:
        raise ValueError("No country labels available")
    if not np.isfinite(original_embeddings).all():
        raise ValueError("Original embeddings contain nonfinite values")

    split_frame = pd.DataFrame(
        {
            "id": ids,
            "split": np.where(validation, "val", "train"),
        }
    )
    split_path = args.output_dir / "train_val_split.parquet"
    if split_path.exists():
        if not pd.read_parquet(split_path).equals(split_frame):
            raise ValueError(
                "Existing train/validation split differs; choose a new output directory"
            )
    else:
        split_frame.to_parquet(split_path, index=False)

    config = {
        "embedding_dir": str(args.embedding_dir),
        "source_dir": str(args.source_dir),
        "n_images": len(ids),
        "n_train": int((~validation).sum()),
        "n_val": int(validation.sum()),
        "n_countries": len(countries),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "models": list(MODELS),
        "conditions": list(CONDITIONS),
    }
    config_path = args.output_dir / "training_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing run configuration differs; choose a new output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Step 3: Train four independent models and persist each checkpoint immediately.
    rows = []
    for condition in CONDITIONS:
        if condition == "original":
            embeddings = original_embeddings
        else:
            condition_ids, embeddings = load_condition_embeddings(args.embedding_dir, condition)
            if condition_ids != ids:
                raise ValueError("Embedding IDs or order differ across conditions")
            if embeddings.shape != original_embeddings.shape:
                raise ValueError("Embedding dimensions differ across conditions")
            if not np.isfinite(embeddings).all():
                raise ValueError("Text-removed embeddings contain nonfinite values")
        for model_type in MODELS:
            checkpoint_path = args.output_dir / f"{model_type}_{condition}.pt"
            if checkpoint_path.exists() and not args.overwrite:
                raise FileExistsError(
                    f"Checkpoint exists: {checkpoint_path}. Use --overwrite to retrain."
                )
            print(f"Training {model_type} / {condition}", flush=True)
            checkpoint, metrics = train_condition(
                model_type, condition, embeddings, labels, validation, countries, args
            )
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            rows.append(metrics)
            print(json.dumps(metrics, indent=2), flush=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "validation_metrics.csv", index=False)
    print(f"Saved four checkpoints to {args.output_dir}", flush=True)


def parse_args(argv=None):
    """
    Input:
        argv: Optional command-line arguments for tests.
    Output:
        args: Validated training configuration.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir",
        type=Path,
        default=Path("output/embeddings/ocr/ocr_500k/train"),
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("output/ocr_500k/train"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/models/ocr_baselines"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.log_every < 1:
        parser.error("epochs, batch-size, patience and log-every must be positive")
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error("lr must be positive and weight-decay must be nonnegative")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between zero and one")
    return args


def main():
    """
    Input:
        None: Command-line arguments.
    Output:
        result: Executes OCR baseline training.
    """
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
