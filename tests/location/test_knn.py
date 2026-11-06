# In this file LLM was used to design the tests.

import numpy as np

import g07.interfaces as I  # noqa: E741
import g07.location.knn as knn
from g07.location import sphere

OSLO = (59.9, 10.7)


def _clustered_embeddings():
    rng = np.random.default_rng(0)
    centres = {"NO": (59.9, 10.7, 0), "JP": (35.7, 139.7, 1)}
    ids, emb, lat, lon, cty = [], [], [], [], []
    for country, (la, lo, axis) in centres.items():
        for i in range(30):
            e = rng.normal(scale=0.1, size=8)
            e[axis] += 3.0
            ids.append(f"{country}{i}")
            emb.append(e)
            lat.append(la + rng.normal(scale=0.5))
            lon.append(lo + rng.normal(scale=0.5))
            cty.append(country)
    return I.EmbeddingSet(ids, np.array(emb), lat, lon, cty, ["train"] * len(ids))


def test_placeholder_predicts_the_right_cluster():
    train = _clustered_embeddings()
    model = knn.KnnPredictor(train, k=10)
    q = np.zeros((2, 8))
    q[0, 0] = 1.0  # looks like the Norwegian cluster
    q[1, 1] = 1.0  # looks like the Japanese cluster
    preds = model.predict(q, ["a", "b"])
    assert sphere.haversine_km(preds[0].point, OSLO) < 100
    assert preds[0].country_probs == {"NO": 1.0}
    assert preds[1].country_probs == {"JP": 1.0}
    assert preds[0].samples.shape == (10, 2)
