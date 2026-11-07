import numpy as np

from g07.interfaces import EmbeddingSet, Prediction
from g07.location.model.scoring import score_splits


class ExactPredictor:
    """Knows the true location of every image."""

    name = "exact"

    def __init__(self, data):
        self.where = {
            i: (float(lat), float(lon))
            for i, lat, lon in zip(data.ids, data.lat, data.lon, strict=True)
        }

    def predict(self, embeddings, image_ids):
        return [Prediction(image_id=i, point=self.where[i]) for i in image_ids]


def test_scoring_writes_predictions_errors_and_rows_for_each_split(tmp_path):
    data = EmbeddingSet(
        ids=["a", "b", "c"],
        embeddings=np.zeros((3, 2), dtype=np.float32),
        lat=np.array([59.9, 48.9, -33.9], dtype=np.float32),
        lon=np.array([10.7, 2.3, 151.2], dtype=np.float32),
        country=["NO", "FR", "AU"],
        split=["val", "test", "train"],
    )
    rows = score_splits(ExactPredictor(data), data, tmp_path)

    scored = {(r.split, r.metric) for r in rows}
    assert {("val", "haversine_km_median"), ("test", "geoscore_mean")} <= scored
    assert not any(r.split == "train" for r in rows)  # only val and test are scored
    assert all(r.value < 1 for r in rows if r.metric == "haversine_km_median")
    assert np.load(tmp_path / "exact_val_errors_km.npy").shape == (1,)
    assert (tmp_path / "exact_test_predictions.json").exists()
