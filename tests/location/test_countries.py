import numpy as np

from g07.interfaces import EmbeddingSet, Prediction
from g07.location.countries import CountryMap
from g07.location.metrics import evaluate_predictions


def images(places, split="train", prefix="img"):
    """places: (country, lat, lon) per image."""
    return EmbeddingSet(
        ids=[f"{prefix}{i}" for i in range(len(places))],
        embeddings=np.zeros((len(places), 2), dtype=np.float32),
        lat=np.array([p[1] for p in places], dtype=np.float32),
        lon=np.array([p[2] for p in places], dtype=np.float32),
        country=[p[0] for p in places],
        split=[split] * len(places),
    )


TRAIN = images([("NO", 59, 10), ("NO", 61, 10), ("FR", 48, 2), ("FR", 46, 2)])
TEST = images([("NO", 60, 10.5), ("FR", 47, 2.5)], split="test", prefix="t")


def test_country_map_gives_centres_and_the_country_of_the_nearest_image():
    countries = CountryMap(TRAIN)
    lat, lon = countries.centre_of("NO")
    assert abs(lat - 60) < 0.1 and abs(lon - 10) < 0.1
    assert countries.country_of(np.array([[58.0, 9.0], [45.0, 3.0]])) == ["NO", "FR"]


def test_a_point_model_also_gets_the_country_accuracy():
    exact = [
        Prediction(image_id=i, point=(lat, lon))
        for i, lat, lon in zip(TEST.ids, TEST.lat, TEST.lon, strict=True)
    ]
    rows, _ = evaluate_predictions(TEST, exact, "m", "test", CountryMap(TRAIN))
    value = {r.metric: r.value for r in rows}
    assert value["country_acc"] == 1.0 and value["haversine_km_median"] < 1


def test_a_country_model_also_gets_distances_to_the_country_centre():
    probs = [{"NO": 0.7, "FR": 0.3}, {"NO": 0.6, "FR": 0.4}]  # right for the first image only
    guesses = [
        Prediction(image_id=i, country_probs=p) for i, p in zip(TEST.ids, probs, strict=True)
    ]
    rows, distances = evaluate_predictions(TEST, guesses, "m", "test", CountryMap(TRAIN))
    value = {r.metric: r.value for r in rows}
    assert value["country_acc"] == 0.5
    assert len(distances) == 2 and value["haversine_km_median"] > 0
    assert {r.notes for r in rows if r.metric == "haversine_km_median"} == {
        "centre of the top country"
    }
