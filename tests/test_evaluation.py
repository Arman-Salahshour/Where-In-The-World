"""Unit tests for shared W1 evaluation metrics."""

import numpy as np
import pytest

from g07.evaluation import (
    country_accuracy,
    evaluate_predictions,
    haversine_km,
    negative_log_likelihood,
)
from g07.interfaces import EmbeddingSet, Prediction, VmfMixture
from g07.location.vmf import kappa_from_km


def test_haversine_known_equator_distance():
    """One degree of longitude at the equator is approximately 111.195 km."""
    actual = np.array([[0, 0], [59.9139, 10.7522]])
    predicted = np.array([[0, 1], [59.9139, 10.7522]])
    np.testing.assert_allclose(haversine_km(actual, predicted), [111.195, 0], atol=0.01)


def test_country_accuracy():
    """Check classification accuracy against known labels."""
    assert country_accuracy(["NO", "FR", "JP"], ["NO", "CA", "JP"]) == pytest.approx(2 / 3)


def test_evaluator_uses_ids_not_prediction_order():
    """Predictions are joined to references by image ID, not by row position."""
    dataset = EmbeddingSet(
        ids=["one", "two"],
        embeddings=np.zeros((2, 3)),
        lat=[0, 0],
        lon=[0, 1],
        country=["NO", "FR"],
        split=["test", "test"],
    )
    predictions = [
        Prediction("two", country_probs={"FR": 1}, point=(0, 1)),
        Prediction("one", country_probs={"NO": 1}, point=(0, 0)),
    ]
    rows, distances = evaluate_predictions(dataset, predictions, "test_model", "test")
    assert {row.metric for row in rows} == {
        "country_acc",
        "haversine_km_mean",
        "haversine_km_median",
    }
    assert all(row.value == pytest.approx(0 if row.metric != "country_acc" else 1) for row in rows)
    np.testing.assert_allclose(distances, 0)


def test_a_nearly_flat_mixture_scores_log_4pi():
    flat = VmfMixture([1.0], [[10.0, 20.0]], [1e-6])
    nll = negative_log_likelihood(np.array([[-33.0, 140.0]]), [flat])
    assert nll[0] == pytest.approx(np.log(4 * np.pi), abs=1e-4)


def test_a_sharp_mixture_scores_better_at_its_centre_than_far_away():
    sharp = VmfMixture([1.0], [[59.9, 10.7]], [kappa_from_km(100.0)])
    near, far = np.array([[59.9, 10.7]]), np.array([[-30.0, 150.0]])
    assert negative_log_likelihood(near, [sharp])[0] < np.log(4 * np.pi)
    assert negative_log_likelihood(far, [sharp])[0] > np.log(4 * np.pi)


def test_evaluate_predictions_adds_an_nll_row():
    emb = EmbeddingSet(
        ["a", "b"], np.zeros((2, 4)), [59.9, 48.9], [10.7, 2.3], ["NO", "FR"], ["val", "val"]
    )
    mix = VmfMixture([1.0], [[55.0, 8.0]], [20.0])
    preds = [Prediction(i, point=(55.0, 8.0), mixture=mix) for i in ("a", "b")]
    rows, _ = evaluate_predictions(emb, preds, "m", "val")
    assert {r.metric for r in rows} == {"haversine_km_mean", "haversine_km_median", "nll"}
