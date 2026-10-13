"""Train W1 CPU MLPs on stored A1 embeddings, or on explicitly marked dummy data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from g07.constants import EMBEDDINGS_PATH
from g07.evaluation import evaluate_predictions
from g07.interfaces import EmbeddingSet, save_predictions, write_results
from g07.models.baselines import MLP, CoordinatePredictor, CountryPredictor


def dummy_embeddings(seed: int = 42) -> EmbeddingSet:
    """Generate repeatable synthetic samples, labels and disjoint splits."""
    rng = np.random.default_rng(seed)
    countries = ["NO", "FR", "JP", "CA"]
    centers = np.array([[60, 11], [47, 2], [36, 138], [46, -75]], dtype=float)
    labels = rng.integers(0, 4, size=160)
    embedding_centers = rng.normal(0, 2, size=(4, 16))
    embeddings = embedding_centers[labels] + rng.normal(0, 0.5, size=(160, 16))
    coordinates = centers[labels] + rng.normal(0, 1, size=(160, 2))
    return EmbeddingSet(
        ids=[f"dummy_{i}" for i in range(160)],
        embeddings=embeddings.astype(np.float32),
        lat=coordinates[:, 0].astype(np.float32),
        lon=coordinates[:, 1].astype(np.float32),
        country=[countries[label] for label in labels],
        split=["train"] * 100 + ["val"] * 30 + ["test"] * 30,
    )


def train_model(
    model: MLP,
    inputs: np.ndarray,
    targets: torch.Tensor,
    epochs: int,
    learning_rate: float,
    classification: bool,
) -> MLP:
    """Fit a small full-batch neural network on CPU."""
    model.train()
    features = torch.as_tensor(inputs, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss() if classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(features)
        if not classification:
            outputs = torch.tanh(outputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("output/baselines"))
    parser.add_argument("--dummy", action="store_true", help="use synthetic data instead of A1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    data = dummy_embeddings(args.seed) if args.dummy else EmbeddingSet.load(args.embeddings)
    train = data.select("train")
    if len(train) == 0:
        raise ValueError("training split is empty")
    if not np.isfinite(train.embeddings).all():
        raise ValueError("training embeddings must be finite")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    input_dim = train.embeddings.shape[1]
    countries = sorted(set(country for country in train.country if country))
    country_model = None
    if countries:
        country_indices = [i for i, country in enumerate(train.country) if country]
        labels = torch.tensor(
            [countries.index(train.country[i]) for i in country_indices], dtype=torch.long
        )
        country_model = train_model(
            MLP(input_dim, len(countries)),
            train.embeddings[country_indices],
            labels,
            args.epochs,
            0.005,
            True,
        )
        torch.save(
            {
                "state_dict": country_model.state_dict(),
                "input_dim": input_dim,
                "countries": countries,
            },
            out / "country_mlp.pt",
        )

    coord_indices = np.flatnonzero(np.isfinite(train.lat) & np.isfinite(train.lon))
    coordinate_model = None
    if len(coord_indices):
        coordinates = np.column_stack((train.lat[coord_indices], train.lon[coord_indices]))
        if np.any(np.abs(coordinates[:, 0]) > 90) or np.any(np.abs(coordinates[:, 1]) > 180):
            raise ValueError("training coordinates are outside geographic bounds")
        scaled = torch.tensor(coordinates / [90.0, 180.0], dtype=torch.float32)
        coordinate_model = train_model(
            MLP(input_dim, 2), train.embeddings[coord_indices], scaled, args.epochs, 0.005, False
        )
        torch.save(
            {
                "state_dict": coordinate_model.state_dict(),
                "input_dim": input_dim,
                "coordinate_scale": [90.0, 180.0],
            },
            out / "coordinate_mlp.pt",
        )

    if country_model is None and coordinate_model is None:
        raise ValueError("no labeled training examples")

    rows = []
    errors = {}
    for split in ("val", "test"):
        subset = data.select(split)
        if not len(subset):
            continue
        for predictor in (
            CountryPredictor(country_model, countries) if country_model is not None else None,
            CoordinatePredictor(coordinate_model) if coordinate_model is not None else None,
        ):
            if predictor is None:
                continue
            predictions = predictor.predict(subset.embeddings, subset.ids)
            save_predictions(predictions, out / f"{predictor.name}_{split}_predictions.json")
            scored, distances = evaluate_predictions(subset, predictions, predictor.name, split)
            rows.extend(scored)
            if len(distances):
                errors[split] = distances

    run_info = {
        "seed": args.seed,
        "epochs": args.epochs,
        "data": "synthetic_dummy" if args.dummy else str(args.embeddings),
        "synthetic": args.dummy,
        "device": "cpu",
        "n_train": len(train),
        "n_val": len(data.select("val")),
        "n_test": len(data.select("test")),
        "nll": "TODO: undefined density; omitted rather than fabricated",
    }
    write_results(rows, out / "results.json", run_info=run_info)
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", "metric", "value", "n", "notes"])
        for row in rows:
            writer.writerow([row.model, row.split, row.metric, row.value, row.n, row.notes])
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    if errors:
        for split, values in errors.items():
            ax.hist(values, bins=min(15, max(1, len(values))), alpha=0.6, label=split)
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No held-out coordinate labels",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_xlabel("Haversine error (km)")
    ax.set_ylabel("Images")
    ax.set_title("Coordinate MLP errors" + (" (SYNTHETIC DATA)" if args.dummy else ""))
    fig.tight_layout()
    fig.savefig(out / "haversine_errors.png", dpi=140)
    plt.close(fig)
    print(f"Saved {len(rows)} metric rows and model artifacts to {out}")


if __name__ == "__main__":
    main()
