"""Metrics for location predictions, the same for every model.

    mean_distance_km         mean of the distances, hurt by a few far misses
    median_distance_km       median of the distances, robust against far misses
    geoscore                 GeoGuessr score of a distance in km
    country_accuracy         share of images with the right country
    negative_log_likelihood  minus the log density at the true location
    evaluate_predictions     all of them for one model and split, as result rows

Distances come from sphere.haversine_km and densities from vmf.vmf_mixture_logpdf.
"""

from collections.abc import Sequence

import numpy as np

from g07.interfaces import EmbeddingSet, Prediction, ResultRow, VmfMixture
from g07.location import sphere, vmf

GEOSCORE_MAX = 5000.0  # points for a perfect guess
GEOSCORE_DECAY_KM = 1492.7  # the score falls by a factor e every 1492.7 km


def mean_distance_km(distances: np.ndarray) -> float:
    """
    Input:
        distances: great circle distances in km, one per image
    Output:
        mean: average distance in km, dominated by the largest errors
    """
    if len(distances) == 0:
        raise ValueError("distances must not be empty")
    return float(np.mean(distances))


def median_distance_km(distances: np.ndarray) -> float:
    """
    Input:
        distances: great circle distances in km, one per image
    Output:
        median: distance in km that half of the images stay below, robust against far misses
    """
    if len(distances) == 0:
        raise ValueError("distances must not be empty")
    return float(np.median(distances))


def geoscore(distance_km: np.ndarray | float) -> np.ndarray | float:
    """GeoGuessr score of a guess that is distance_km away: 5000 * exp(-distance / 1492.7).

    A perfect guess scores 5000, a guess 1500 km away about 1840 and one on the other side of
    the Earth about 0. The formula is fitted to the game (Haas et al., 2024) and also used by
    Astruc et al. (2024) and Dufour et al. (2025). Unlike the mean distance, a single far off
    guess costs at most 5000 points.
    """
    return GEOSCORE_MAX * np.exp(-np.asarray(distance_km, dtype=float) / GEOSCORE_DECAY_KM)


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
        true_coords: reference coordinates (latitude, longitude) in degrees, shape (N, 2)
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
        distances = sphere.haversine_km(true_coords, pred_coords)
        rows.extend(
            [
                ResultRow(
                    model, split, "haversine_km_mean", mean_distance_km(distances), len(distances)
                ),
                ResultRow(
                    model,
                    split,
                    "haversine_km_median",
                    median_distance_km(distances),
                    len(distances),
                ),
                ResultRow(
                    model,
                    split,
                    "geoscore_mean",
                    float(np.mean(geoscore(distances))),
                    len(distances),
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
