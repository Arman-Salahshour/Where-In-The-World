"""Unit tests for shared W1 evaluation metrics."""

import numpy as np
import pytest

from g07.evaluation import (
    country_accuracy,
    evaluate_predictions,
    haversine_km,
    negative_log_likelihood,
)
from g07.interfaces import EmbeddingSet, Prediction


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


def test_nll_remains_explicit_stub():
    """NLL cannot silently report a fictional metric."""
    with pytest.raises(NotImplementedError):
        negative_log_likelihood()
