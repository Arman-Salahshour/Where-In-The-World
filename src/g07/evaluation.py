"""Reusable, model-independent evaluation for J1 predictions."""

from collections.abc import Sequence

import numpy as np

from g07.interfaces import EmbeddingSet, Prediction, ResultRow, VmfMixture
from g07.location import sphere, vmf


def haversine_km(true_coords: np.ndarray, predicted_coords: np.ndarray) -> np.ndarray:
    """
    Input:
        true_coords: array of reference coordinates (latitude, longitude) in degrees
        predicted_coords: array of predicted coordinates in degrees
    Output:
        distances: great-circle distances in kilometers, one per coordinate pair
    """
    actual = np.asarray(true_coords, dtype=float)
    predicted = np.asarray(predicted_coords, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError("coordinates must have matching shapes (N, 2)")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("coordinates must be finite")
    if np.any(np.abs(actual[:, 0]) > 90) or np.any(np.abs(predicted[:, 0]) > 90):
        raise ValueError("latitudes must be within [-90, 90]")
    if np.any(np.abs(actual[:, 1]) > 180) or np.any(np.abs(predicted[:, 1]) > 180):
        raise ValueError("longitudes must be within [-180, 180]")

    return sphere.haversine_km(actual, predicted)


def country_accuracy(true_countries: Sequence[str], predictions: Sequence[str]) -> float:
    """
    Input:
        true_countries: reference country codes
        predictions: predicted country codes
    Output:
        accuracy: fraction of exact matches
    """
    if len(true_countries) != len(predictions) or not true_countries:
        raise ValueError("country inputs must be nonempty and have equal length")
    return float(np.mean(np.asarray(true_countries) == np.asarray(predictions)))


def negative_log_likelihood(true_coords: np.ndarray, mixtures: Sequence[VmfMixture]) -> np.ndarray:
    """
    Input:
        true_coords: reference coordinates (latitude, lonitude) in degrees, shape (N, 2)
        mixtures: one predicted density per reference location

    Output:
        nll:    minus the log density at the true location, in nats per steradian, shape (N,).
                A uniform density on the globe scores log(4 pi), about 2.53. Lower is better.
    """
    true_coords = np.asarray(true_coords, dtype=float)
    return np.array(
        [
            -float(vmf.vmf_mixture_logpdf(t, m.weights, m.mus, m.kappas))
            for t, m in zip(true_coords, mixtures, strict=True)
        ]
    )


def evaluate_predictions(
    dataset: EmbeddingSet, predictions: Sequence[Prediction], model: str, split: str
) -> tuple[list[ResultRow], np.ndarray]:
    """Evaluate available point/country predictions aligned by image ID."""
    reference = dict(zip(dataset.ids, range(len(dataset)), strict=True))
    if len(reference) != len(dataset):
        raise ValueError("reference image IDs must be unique")
    if len(predictions) != len(dataset) or {p.image_id for p in predictions} != set(reference):
        raise ValueError("predictions must contain exactly one item per reference image")
    if len({p.image_id for p in predictions}) != len(predictions):
        raise ValueError("duplicate predicted image IDs")

    rows = []
    known_country = [
        (dataset.country[reference[p.image_id]], max(p.country_probs, key=p.country_probs.get))
        for p in predictions
        if p.country_probs is not None and dataset.country[reference[p.image_id]]
    ]
    if known_country:
        actual, predicted = zip(*known_country, strict=True)
        rows.append(
            ResultRow(model, split, "country_acc", country_accuracy(actual, predicted), len(actual))
        )

    valid_points = [
        (dataset.lat[reference[p.image_id]], dataset.lon[reference[p.image_id]], p.point)
        for p in predictions
        if p.point is not None
        and np.isfinite(dataset.lat[reference[p.image_id]])
        and np.isfinite(dataset.lon[reference[p.image_id]])
    ]
    distances = np.array([], dtype=float)
    if valid_points:
        true_coords = np.array([[lat, lon] for lat, lon, _ in valid_points])
        pred_coords = np.array([point for _, _, point in valid_points])
        distances = haversine_km(true_coords, pred_coords)
        rows.extend(
            [
                ResultRow(
                    model, split, "haversine_km_mean", float(np.mean(distances)), len(distances)
                ),
                ResultRow(
                    model, split, "haversine_km_median", float(np.median(distances)), len(distances)
                ),
            ]
        )

    with_density = [
        (dataset.lat[reference[p.image_id]], dataset.lon[reference[p.image_id]], p.mixture)
        for p in predictions
        if p.mixture is not None
        and np.isfinite(dataset.lat[reference[p.image_id]])
        and np.isfinite(dataset.lon[reference[p.image_id]])
    ]
    if with_density:
        true_coords = np.array([[lat, lon] for lat, lon, _ in with_density])
        nll = negative_log_likelihood(true_coords, [m for _, _, m in with_density])
        rows.append(ResultRow(model, split, "nll", float(np.mean(nll)), len(nll)))

    return rows, distances
