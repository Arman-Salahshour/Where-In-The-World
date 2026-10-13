"""Unit tests for the J1-compatible W1 predictors."""

import numpy as np

from g07.interfaces import Prediction
from g07.models.baselines import MLP, CoordinatePredictor, CountryPredictor


def test_predictors_follow_j1_contract():
    """Outputs match ID order and contain valid J1 Prediction objects."""
    features = np.zeros((3, 8), dtype=np.float32)
    ids = ["a", "b", "c"]
    country = CountryPredictor(MLP(8, 2), ["NO", "FR"])
    coordinate = CoordinatePredictor(MLP(8, 2))
    for predictor in (country, coordinate):
        predictions = predictor.predict(features, ids)
        assert [prediction.image_id for prediction in predictions] == ids
        assert all(isinstance(prediction, Prediction) for prediction in predictions)
    assert all(
        prediction.country_probs is not None for prediction in country.predict(features, ids)
    )
    assert all(prediction.point is not None for prediction in coordinate.predict(features, ids))
