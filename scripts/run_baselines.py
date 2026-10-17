"""Train W1 CPU MLPs on stored A1 embeddings, or on explicitly marked dummy data."""

import argparse
import copy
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
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from g07.constants import EMBEDDINGS_PATH
from g07.evaluation import evaluate_predictions
from g07.interfaces import EmbeddingSet, save_predictions, write_results
from g07.models.baselines import MLP, CoordinatePredictor, CountryPredictor
from g07.models.placeholder_a import KnnPlaceholder
from g07.sphere import haversine_km

COORD_SCALE = np.array([90.0, 180.0])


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


def _median_km(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    km = haversine_km(targets.numpy() * COORD_SCALE, outputs.numpy() * COORD_SCALE)
    return float(np.median(km))


@torch.no_grad()
def _evaluate(model, inputs, targets, loss_fn, classification) -> tuple[float, str, float]:
    """(loss, readable metric, selection score) on the full (inputs, targets), in eval mode.

    Readable metric: accuracy (classifier) or median error in km (regressor).
    Selection score for early stopping, lower is better: val loss (classifier), median km
    (regressor).
    """
    was_training = model.training
    model.eval()
    outputs = model(torch.as_tensor(inputs, dtype=torch.float32))
    if not classification:
        outputs = torch.tanh(outputs)
    loss = loss_fn(outputs, targets).item()
    model.train(was_training)
    if classification:
        return loss, f"acc {(outputs.argmax(1) == targets).float().mean():.3f}", loss
    km = _median_km(outputs, targets)
    return loss, f"median {km:7.0f} km", km


def _log_epoch(model, epoch, epochs, features, targets, loss_fn, classification, val):
    """One line per logged epoch: train loss + metric, and the same on val if given."""
    loss, metric, _ = _evaluate(model, features, targets, loss_fn, classification)
    line = f"  epoch {epoch + 1:4d}/{epochs}  train loss {loss:.4f}  {metric}"
    if val is not None:
        val_loss, val_metric, _ = _evaluate(model, val[0], val[1], loss_fn, classification)
        line += f"  |  val loss {val_loss:.4f}  {val_metric}"
    print(line)


def _val_sets(data: EmbeddingSet, countries: list[str]) -> tuple:
    """Val inputs/targets in the training format. Only built with --verbose or --early-stopping."""
    val = data.select("val")
    if not len(val):
        return None, None
    keep = [i for i, c in enumerate(val.country) if c in countries]  # unseen countries: no logit
    country_val = None
    if keep:
        labels = torch.tensor([countries.index(val.country[i]) for i in keep], dtype=torch.long)
        country_val = (val.embeddings[keep], labels)
    print(
        f"val: {len(val)} images, {len(val) - len(keep)} with a country unseen in train (skipped)"
    )
    ok = np.flatnonzero(np.isfinite(val.lat) & np.isfinite(val.lon))
    coords = np.column_stack((val.lat[ok], val.lon[ok])) / COORD_SCALE
    coord_val = (val.embeddings[ok], torch.tensor(coords, dtype=torch.float32)) if len(ok) else None
    return country_val, coord_val


def train_model(
    model: MLP,
    inputs: np.ndarray,
    targets: torch.Tensor,
    epochs: int,
    learning_rate: float,
    classification: bool,
    verbose: bool = False,
    val: tuple[np.ndarray, torch.Tensor] | None = None,
    log_every: int = 10,
    batch_size: int = 0,
    weight_decay: float = 0.0,
    early_stopping: bool = False,
    patience: int = 0,
) -> MLP:
    """Fit a small neural network on CPU. Defaults reproduce the original full-batch Adam run.

    verbose: print train loss and metric (accuracy or median km) every `log_every` epochs,
    plus the same on `val` = (inputs, targets) if given, to see under- or overfitting.
    batch_size: 0 = full batch (one step per epoch), else shuffled mini-batches of this size.
    weight_decay: > 0 switches Adam to AdamW with this decoupled weight decay.
    early_stopping: score `val` after every epoch and restore the best weights at the end
    (val loss for the classifier, val median km for the regressor). patience > 0 also stops
    training after that many epochs without improvement.
    The chosen epoch is stored in model.train_info.
    """
    model.train()
    features = torch.as_tensor(inputs, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss() if classification else nn.MSELoss()
    optimizer_cls = torch.optim.AdamW if weight_decay > 0 else torch.optim.Adam
    optimizer = optimizer_cls(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    n = len(features)
    step = batch_size if 0 < batch_size < n else n
    if early_stopping and val is None:
        print("  early stopping needs a val split: training without it")
        early_stopping = False
    if verbose:
        kind = "country classifier" if classification else "coordinate regressor"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{kind}: {n} train images, {n_params:,} params, {-(-n // step)} steps per epoch")
        if classification:
            majority = torch.bincount(targets).max().item() / len(targets)
            print(f"  majority-class train accuracy (the bar to beat): {majority:.3f}")

    best_score, best_state, best_epoch, waited = float("inf"), None, epochs - 1, 0
    for epoch in range(epochs):
        order = torch.randperm(n) if step < n else torch.arange(n)
        for start in range(0, n, step):
            idx = order[start : start + step]
            optimizer.zero_grad()
            outputs = model(features[idx])
            if not classification:
                outputs = torch.tanh(outputs)
            loss = loss_fn(outputs, targets[idx])
            loss.backward()
            optimizer.step()

        stop = False
        if early_stopping:
            _, _, score = _evaluate(model, val[0], val[1], loss_fn, classification)
            if score < best_score:
                best_score, best_epoch, waited = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                stop = patience > 0 and waited >= patience
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1 or stop):
            _log_epoch(model, epoch, epochs, features, targets, loss_fn, classification, val)
        if stop:
            if verbose:
                print(f"  stopped: no val improvement for {patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            unit = "loss" if classification else "median km"
            print(f"  restored best epoch {best_epoch + 1} (val {unit} {best_score:.4g})")
    model.train_info = {"epochs_run": epoch + 1, "best_epoch": best_epoch + 1}
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("output/baselines"))
    parser.add_argument("--dummy", action="store_true", help="use synthetic data instead of A1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verbose", action="store_true", help="print train/val loss and metrics while training"
    )
    parser.add_argument("--log-every", type=int, default=10, help="epochs between verbose lines")
    parser.add_argument("--lr", type=float, default=0.005, help="learning rate of both MLPs")
    parser.add_argument(
        "--batch-size", type=int, default=0, help="0 = full batch (original), else mini-batches"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0, help="> 0 uses AdamW with this weight decay"
    )
    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="keep the weights of the best val epoch (val loss / val median km)",
    )
    parser.add_argument(
        "--patience", type=int, default=0, help="with --early-stopping: stop after N bad epochs"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.lr <= 0 or args.batch_size < 0 or args.weight_decay < 0 or args.patience < 0:
        parser.error("--lr must be positive; --batch-size, --weight-decay, --patience >= 0")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    hparams = dict(
        verbose=args.verbose,
        log_every=args.log_every,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        early_stopping=args.early_stopping,
        patience=args.patience,
    )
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
    need_val = args.verbose or args.early_stopping
    country_val, coord_val = _val_sets(data, countries) if need_val else (None, None)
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
            args.lr,
            True,
            val=country_val,
            **hparams,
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
            MLP(input_dim, 2),
            train.embeddings[coord_indices],
            scaled,
            args.epochs,
            args.lr,
            False,
            val=coord_val,
            **hparams,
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
            KnnPlaceholder(train),
        ):
            if predictor is None:
                continue
            predictions = predictor.predict(subset.embeddings, subset.ids)
            save_predictions(predictions, out / f"{predictor.name}_{split}_predictions.json")
            scored, distances = evaluate_predictions(subset, predictions, predictor.name, split)
            rows.extend(scored)
            if len(distances) and predictor.name == "coordinate_mlp":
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
        "lr": args.lr,
        "batch_size": args.batch_size or "full",
        "weight_decay": args.weight_decay,
        "early_stopping": args.early_stopping,
        "patience": args.patience,
    }
    for name, model in (("country_mlp", country_model), ("coordinate_mlp", coordinate_model)):
        if model is not None:
            run_info[name] = model.train_info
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
