"""Train the baselines and the J6 vMF head on stored embeddings and write the results table.

    embeddings (A1)  ->  fit_country, fit_coordinate, fit_vmf     one model each
                     ->  score: predict val and test, scored by the shared evaluation
                     ->  write_outputs, plot_errors:  results.csv, results.json, histogram

Without --dummy the stored A1 embeddings are used, with it a small synthetic set (marked as such).
"""

import argparse
import csv
import json
import os
from pathlib import Path

# Before importing matplotlib: a script never shows plots, and a Jupyter kernel exports
# MPLBACKEND=module://matplotlib_inline... to every `!python ...` it starts.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib  # noqa: E402
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from g07.constants import EMBEDDINGS_PATH
from g07.evaluation import evaluate_predictions
from g07.interfaces import EmbeddingSet, save_predictions, write_results
from g07.location.knn import KnnPredictor
from g07.location.runlog import log_run
from g07.location.vmf_head import VmfPredictor, fit_from_embeddings
from g07.models.baseline_training import COORD_SCALE, train_model, val_sets
from g07.models.baselines import MLP, CoordinatePredictor, CountryPredictor

# Data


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


def load_data(args: argparse.Namespace) -> tuple[EmbeddingSet, EmbeddingSet]:
    """All embeddings and their train part, checked."""
    data = dummy_embeddings(args.seed) if args.dummy else EmbeddingSet.load(args.embeddings)
    train = data.select("train")
    if len(train) == 0:
        raise ValueError("training split is empty")
    if not np.isfinite(train.embeddings).all():
        raise ValueError("training embeddings must be finite")
    return data, train


# One function per model


def fit_country(train, countries, val, options, args, out):
    """Country classifier on the train rows that have a country. None if there are none."""
    if not countries:
        return None
    input_dim = train.embeddings.shape[1]
    indices = [i for i, country in enumerate(train.country) if country]
    labels = torch.tensor([countries.index(train.country[i]) for i in indices], dtype=torch.long)
    model = train_model(
        MLP(input_dim, len(countries)),
        train.embeddings[indices],
        labels,
        args.epochs,
        args.lr,
        True,
        val=val,
        **options,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "countries": countries,
        },
        out / "country_mlp.pt",
    )
    return model


def fit_coordinate(train, val, options, args, out):
    """Coordinate regressor on the train rows that have coordinates. None if there are none."""
    indices = np.flatnonzero(np.isfinite(train.lat) & np.isfinite(train.lon))
    if not len(indices):
        return None
    coordinates = np.column_stack((train.lat[indices], train.lon[indices]))
    if np.any(np.abs(coordinates[:, 0]) > 90) or np.any(np.abs(coordinates[:, 1]) > 180):
        raise ValueError("training coordinates are outside geographic bounds")
    input_dim = train.embeddings.shape[1]
    model = train_model(
        MLP(input_dim, 2),
        train.embeddings[indices],
        torch.tensor(coordinates / COORD_SCALE, dtype=torch.float32),
        args.epochs,
        args.lr,
        False,
        val=val,
        **options,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "coordinate_scale": COORD_SCALE.tolist(),
        },
        out / "coordinate_mlp.pt",
    )
    return model


def fit_vmf(train, val_data, args, out):
    """The J6 head: a vMF mixture on the embedding, trained with the NLL of the true location."""
    head = fit_from_embeddings(
        train,
        val_data,
        k=args.components,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size or 256,
        early_stopping=args.early_stopping,
        patience=args.patience,
        verbose=args.verbose,
    )
    torch.save(
        {
            "state_dict": head.state_dict(),
            "input_dim": train.embeddings.shape[1],
            "components": args.components,
        },
        out / "vmf_head.pt",
    )
    return head


# Scoring and output


def score(data: EmbeddingSet, predictors: list, out: Path) -> tuple[list, dict]:
    """Predict val and test with every predictor, save the predictions and score them.
    Returns the metric rows and the haversine errors of the coordinate MLP per split."""
    rows, errors = [], {}
    for split in ("val", "test"):
        subset = data.select(split)
        if not len(subset):
            continue
        for predictor in predictors:
            predictions = predictor.predict(subset.embeddings, subset.ids)
            save_predictions(predictions, out / f"{predictor.name}_{split}_predictions.json")
            scored, distances = evaluate_predictions(subset, predictions, predictor.name, split)
            rows.extend(scored)
            if len(distances):
                np.save(out / f"{predictor.name}_{split}_errors_km.npy", distances)
            if len(distances) and predictor.name == "coordinate_mlp":
                errors[split] = distances
    return rows, errors


def make_run_info(args, data: EmbeddingSet, train: EmbeddingSet, fitted: dict) -> dict:
    info = {
        "seed": args.seed,
        "epochs": args.epochs,
        "data": "synthetic_dummy" if args.dummy else str(args.embeddings),
        "synthetic": args.dummy,
        "device": "cpu",
        "n_train": len(train),
        "n_val": len(data.select("val")),
        "n_test": len(data.select("test")),
        "lr": args.lr,
        "batch_size": args.batch_size or "full",
        "weight_decay": args.weight_decay,
        "early_stopping": args.early_stopping,
        "patience": args.patience,
        "vmf_components": args.components,
    }
    for name, model in fitted.items():
        if model is not None:
            info[name] = model.train_info
    return info


def write_outputs(out: Path, rows: list, run_info: dict) -> None:
    write_results(rows, out / "results.json", run_info=run_info)
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", "metric", "value", "n", "notes"])
        for row in rows:
            writer.writerow([row.model, row.split, row.metric, row.value, row.n, row.notes])
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))


def plot_errors(errors: dict, path: Path, synthetic: bool) -> None:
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
    ax.set_title("Coordinate MLP errors" + (" (SYNTHETIC DATA)" if synthetic else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# Command line


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("output/baselines"))
    parser.add_argument("--dummy", action="store_true", help="use synthetic data instead of A1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print train/val loss and metrics while training",
    )
    parser.add_argument("--log-every", type=int, default=10, help="epochs between verbose lines")
    parser.add_argument("--lr", type=float, default=0.005, help="learning rate of all models")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="0 = full batch (original), else mini-batches",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="> 0 uses AdamW with this weight decay",
    )
    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="keep the weights of the best val epoch (val loss / val median km / val NLL)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="with --early-stopping: stop after N bad epochs",
    )
    parser.add_argument("--components", type=int, default=5, help="vMF mixture components")
    parser.add_argument("--tag", default="", help="short label of this experiment in the run log")
    parser.add_argument("--no-log", action="store_true", help="do not append to the run log")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.lr <= 0 or args.batch_size < 0 or args.weight_decay < 0 or args.patience < 0:
        parser.error("--lr must be positive; --batch-size, --weight-decay, --patience >= 0")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    if args.components < 1:
        parser.error("--components must be positive")
    return args


def main() -> None:
    args = parse_args()
    options = dict(
        verbose=args.verbose,
        log_every=args.log_every,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        early_stopping=args.early_stopping,
        patience=args.patience,
    )
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    data, train = load_data(args)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    countries = sorted({country for country in train.country if country})
    need_val = args.verbose or args.early_stopping
    country_val, coord_val = val_sets(data, countries) if need_val else (None, None)
    country_model = fit_country(train, countries, country_val, options, args, out)
    coordinate_model = fit_coordinate(train, coord_val, options, args, out)
    if country_model is None and coordinate_model is None:
        raise ValueError("no labeled training examples")
    vmf_head = None
    if coordinate_model is not None:  # there are train rows with coordinates
        vmf_head = fit_vmf(train, data.select("val"), args, out)

    predictors = [
        CountryPredictor(country_model, countries) if country_model is not None else None,
        CoordinatePredictor(coordinate_model) if coordinate_model is not None else None,
        KnnPredictor(train),
        VmfPredictor(vmf_head) if vmf_head is not None else None,
    ]
    rows, errors = score(data, [p for p in predictors if p is not None], out)

    fitted = {
        "country_mlp": country_model,
        "coordinate_mlp": coordinate_model,
        "vmf_head": vmf_head,
    }
    run_info = make_run_info(args, data, train, fitted)
    write_outputs(out, rows, run_info)
    if not (args.dummy or args.no_log):
        print("logged as run", log_run(rows, run_info, out, tag=args.tag))
    plot_errors(errors, out / "haversine_errors.png", args.dummy)
    print(f"Saved {len(rows)} metric rows and model artifacts to {out}")


if __name__ == "__main__":
    main()
