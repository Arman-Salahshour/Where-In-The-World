import numpy as np
import pytest

from g07.interfaces import EmbeddingSet
from g07.location import sphere, vmf
from g07.location.metrics import evaluate_predictions
from g07.location.model import knn
from g07.location.model.knn import KnnConfig, KnnModel, KnnPredictor


def world(n, seed):
    """Images whose embedding is a fixed nonlinear function of the location, plus a little noise."""
    rng = np.random.default_rng(seed)
    latlon = sphere.sample_uniform(n, rng)
    encoder = np.random.default_rng(123).normal(size=(3, 32))
    embeddings = np.tanh(2 * sphere.latlon_to_xyz(latlon) @ encoder)
    embeddings += 0.02 * rng.normal(size=(n, 32))
    return EmbeddingSet(
        ids=[f"img{seed}_{i}" for i in range(n)],
        embeddings=embeddings.astype(np.float32),
        lat=latlon[:, 0].astype(np.float32),
        lon=latlon[:, 1].astype(np.float32),
        country=[""] * n,
        split=["train"] * n,
    )


def with_countries(data, codes):
    data.country = [codes[int(lat > 0)] for lat in data.lat]
    return data


def test_a_train_image_is_its_own_nearest_neighbour():
    train = world(300, 0)
    similarities, indices = KnnModel(train, "cpu").nearest(train.embeddings[:5], k=3)
    assert list(indices[:, 0]) == [0, 1, 2, 3, 4]
    assert np.allclose(similarities[:, 0], 1, atol=1e-5)


@pytest.mark.parametrize("rule", knn.POINT_RULES)
def test_neighbours_locate_images_of_a_smooth_map(rule):
    train, test = (
        with_countries(world(3000, 0), ("S", "N")),
        with_countries(world(200, 1), ("S", "N")),
    )
    predictor = KnnPredictor(KnnModel(train, "cpu"), KnnConfig(k=5, point=rule))
    predictions = predictor.predict(test.embeddings, test.ids)
    rows, distances = evaluate_predictions(test, predictions, knn.NAME, "val")
    scores = {r.metric: r.value for r in rows}
    assert np.median(distances) < 1500  # a random guess is 10,000 km off
    assert scores["country_acc"] > 0.9
    assert np.isfinite(scores["nll"])


def test_the_density_and_the_country_probabilities_add_up():
    train = with_countries(world(500, 0), ("S", "N"))
    prediction = KnnPredictor(KnnModel(train, "cpu")).predict(train.embeddings[:1], train.ids[:1])[
        0
    ]
    assert abs(sum(prediction.mixture.weights) - 1) < 1e-6
    assert abs(sum(prediction.country_probs.values()) - 1) < 1e-6


def test_the_uniform_part_keeps_the_density_finite_far_from_all_neighbours():
    train = with_countries(world(500, 0), ("S", "N"))
    for floor in (0.0, 0.1):
        config = KnnConfig(k=3, bandwidth_km=50, uniform_weight=floor)
        mixture = (
            KnnPredictor(KnnModel(train, "cpu"), config)
            .predict(train.embeddings[:1], train.ids[:1])[0]
            .mixture
        )
        assert abs(sum(mixture.weights) - 1) < 1e-6
        far = -vmf.vmf_mixture_logpdf(
            np.array([[89.0, 0.0], [-89.0, 0.0]]), mixture.weights, mixture.mus, mixture.kappas
        )
        # with the uniform part the loss is at most log(4 pi / floor)
        assert (far < np.log(4 * np.pi / floor) + 1e-6).all() if floor else far.max() > 20


def test_an_unknown_point_rule_or_uniform_weight_is_rejected():
    with pytest.raises(ValueError):
        KnnConfig(point="median")
    with pytest.raises(ValueError):
        KnnConfig(uniform_weight=1.0)
