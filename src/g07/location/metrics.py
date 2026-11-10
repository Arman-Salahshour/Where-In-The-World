"""Metrics for location predictions, the same for every model.

    mean_distance_km         mean of the distances, hurt by a few far misses
    median_distance_km       median of the distances, robust against far misses
    geoscore                 GeoGuessr score of a distance in km
    distance_summary         median, mean and GeoScore of a set of distances in one dict
    country_accuracy         share of images with the right country
    negative_log_likelihood  minus the log density at the true location
    localizability           negative entropy of the predicted density, how peaked it is
    evaluate_predictions     all of them for one model and split, as result rows

Distances come from sphere.haversine_km and densities from vmf.vmf_mixture_logpdf.
"""

from collections.abc import Sequence

import numpy as np

from g07.interfaces import EmbeddingSet, Prediction, ResultRow, VmfMixture
from g07.location import sphere, vmf
from g07.location.countries import CountryMap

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


def distance_summary(distances_km: np.ndarray) -> dict[str, float]:
    """Median and mean of the distances in km and the mean GeoScore, as a dict."""
    return {
        "median_km": median_distance_km(distances_km),
        "mean_km": mean_distance_km(distances_km),
        "geoscore": float(np.mean(geoscore(distances_km))),
    }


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


def localizability(
    mixtures: Sequence[VmfMixture], n_samples: int = 1000, seed: int = 0
) -> np.ndarray:
    """
    Localizability of Dufour et al. (2025, Eq. 19): the integral of p log p, the negative
    entropy of the predicted density, estimated by Monte Carlo with samples from the density.

    Input:
        mixtures: one predicted density per image
        n_samples: samples per image (the paper uses 10,000)
        seed: seed of the sampler

    Output:
        values: one value per image in nats per steradian, shape (N,).
                A uniform density gives -log(4 pi), about -2.53. Higher means more peaked.
                It needs no true location, so it says how sure the model is, not if it is right.
    """
    rng = np.random.default_rng(seed)
    values = []
    for m in mixtures:
        samples = vmf.sample_vmf_mixture(m.weights, m.mus, m.kappas, n_samples, rng)
        values.append(float(np.mean(vmf.vmf_mixture_logpdf(samples, m.weights, m.mus, m.kappas))))
    return np.array(values)


def evaluate_predictions(
    dataset: EmbeddingSet,
    predictions: Sequence[Prediction],
    model: str,
    split: str,
    countries: CountryMap | None = None,
) -> tuple[list[ResultRow], np.ndarray]:
    """Evaluate the predictions of one model, aligned by image ID.

    A prediction can have country probabilities, a point and a density. With a CountryMap
    a model with only a point also gets country scores (the country of the nearest train image)
    and a model with only country probabilities also gets distances (to the centre of its top
    country). Those rows say so in their notes.
    """
    reference = dict(zip(dataset.ids, range(len(dataset)), strict=True))
    if len(reference) != len(dataset):
        raise ValueError("reference image IDs must be unique")
    if len(predictions) != len(dataset) or {p.image_id for p in predictions} != set(reference):
        raise ValueError("predictions must contain exactly one item per reference image")
    if len({p.image_id for p in predictions}) != len(predictions):
        raise ValueError("duplicate predicted image IDs")

    rows = [
        *_country_rows(dataset, reference, predictions, model, split, countries),
        *_density_rows(dataset, reference, predictions, model, split),
    ]
    distance_rows, distances = _distance_rows(
        dataset, reference, predictions, model, split, countries
    )
    return rows + distance_rows, distances


def _top_country(prediction: Prediction) -> str:
    return max(prediction.country_probs, key=prediction.country_probs.get)


def _has_location(dataset: EmbeddingSet, index: int) -> bool:
    return bool(np.isfinite(dataset.lat[index]) and np.isfinite(dataset.lon[index]))


def _country_rows(dataset, reference, predictions, model, split, countries) -> list[ResultRow]:
    labelled = [p for p in predictions if dataset.country[reference[p.image_id]]]
    with_probs = [p for p in labelled if p.country_probs is not None]
    from_point = [p for p in labelled if p.country_probs is None and p.point is not None]
    rows = []
    if with_probs:
        true = [dataset.country[reference[p.image_id]] for p in with_probs]
        guess = [_top_country(p) for p in with_probs]
        rows.append(
            ResultRow(model, split, "country_acc", country_accuracy(true, guess), len(true))
        )
    elif from_point and countries is not None:
        true = [dataset.country[reference[p.image_id]] for p in from_point]
        guess = countries.country_of(np.array([p.point for p in from_point]))
        note = "country of the nearest train image"
        rows.append(
            ResultRow(model, split, "country_acc", country_accuracy(true, guess), len(true), note)
        )
    return rows


def _distance_rows(dataset, reference, predictions, model, split, countries):
    guesses, notes = [], ""
    for p in predictions:
        index = reference[p.image_id]
        if not _has_location(dataset, index):
            continue
        if p.point is not None:
            guesses.append((index, p.point))
        elif p.country_probs is not None and countries is not None:
            guesses.append((index, countries.centre_of(_top_country(p))))
            notes = "centre of the top country"
    if not guesses:
        return [], np.array([], dtype=float)
    true = np.array([[dataset.lat[i], dataset.lon[i]] for i, _ in guesses])
    distances = sphere.haversine_km(true, np.array([point for _, point in guesses]))
    n = len(distances)

    def row(metric: str, value: float) -> ResultRow:
        return ResultRow(model, split, metric, value, n, notes)

    rows = [
        row("haversine_km_mean", mean_distance_km(distances)),
        row("haversine_km_median", median_distance_km(distances)),
        row("geoscore_mean", float(np.mean(geoscore(distances)))),
    ]
    return rows, distances


def _density_rows(dataset, reference, predictions, model, split) -> list[ResultRow]:
    with_density = [
        (dataset.lat[reference[p.image_id]], dataset.lon[reference[p.image_id]], p.mixture)
        for p in predictions
        if p.mixture is not None and _has_location(dataset, reference[p.image_id])
    ]
    if not with_density:
        return []
    true = np.array([[lat, lon] for lat, lon, _ in with_density])
    nll = negative_log_likelihood(true, [m for _, _, m in with_density])
    loc = localizability([m for _, _, m in with_density])
    return [
        ResultRow(model, split, "nll", float(np.mean(nll)), len(nll)),
        ResultRow(model, split, "localizability", float(np.mean(loc)), len(loc)),
    ]
