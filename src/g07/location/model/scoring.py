"""Score a trained model on the val and test split and keep what the report needs.

    score_splits   predictions, per-image errors and the metric rows of one model

The file names ({model}_{split}_predictions.json and {model}_{split}_errors_km.npy) are the ones
the report reads for its error curves.

A predictor can give its density as a vMF mixture in every Prediction. A predictor whose density
is not a mixture (the flow) has two methods instead, and gets the nll and localizability rows
from them. The values of every image are saved next to the errors, in the same image order:

    log_density(embeddings, latlon)   log density at the true locations, shape (N,)
    localizability(embeddings)        negative entropy of the predicted density, shape (N,)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from g07.interfaces import EmbeddingSet, Predictor, ResultRow, save_predictions
from g07.location.countries import CountryMap
from g07.location.metrics import evaluate_predictions


def score_splits(
    predictor: Predictor,
    data: EmbeddingSet,
    out_dir: str | Path,
    splits: Sequence[str] = ("val", "test"),
    countries: CountryMap | None = None,
) -> list[ResultRow]:
    """Predict every split that has rows, save predictions and errors, return the metric rows.

    With a CountryMap (see countries.py) point models also get country scores and country
    models also get distances.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in splits:
        subset = data.select(split)
        if not len(subset):
            continue
        predictions = predictor.predict(subset.embeddings, subset.ids)
        save_predictions(predictions, out_dir / f"{predictor.name}_{split}_predictions.json")
        scored, distances = evaluate_predictions(
            subset, predictions, predictor.name, split, countries
        )
        rows.extend(scored)
        if len(distances):
            np.save(out_dir / f"{predictor.name}_{split}_errors_km.npy", distances)
        rows.extend(_density_rows(predictor, subset, split, out_dir))
    return rows


def _density_rows(
    predictor: Predictor, subset: EmbeddingSet, split: str, out_dir: Path
) -> list[ResultRow]:
    """The nll and localizability rows of a predictor that has log_density and localizability."""
    if not (hasattr(predictor, "log_density") and hasattr(predictor, "localizability")):
        return []
    embeddings, latlon = subset.located()
    if not len(latlon):
        return []
    nll = -predictor.log_density(embeddings, latlon)
    localizability = predictor.localizability(embeddings)
    np.save(out_dir / f"{predictor.name}_{split}_nll.npy", nll)
    np.save(out_dir / f"{predictor.name}_{split}_localizability.npy", localizability)
    return [
        ResultRow(predictor.name, split, "nll", float(np.mean(nll)), len(nll)),
        ResultRow(
            predictor.name, split, "localizability", float(np.mean(localizability)), len(nll)
        ),
    ]
