import numpy as np
import pytest

from g07.interfaces import EmbeddingSet, Prediction, VmfMixture
from g07.location import sphere
from g07.location.metrics import (
    GEOSCORE_DECAY_KM,
    country_accuracy,
    distance_summary,
    evaluate_predictions,
    geoscore,
    localizability,
    mean_distance_km,
    median_distance_km,
    negative_log_likelihood,
)
from g07.location.vmf import kappa_from_km

OSLO = (59.9, 10.7)


def test_mean_and_median_distance():
    distances = np.array([10.0, 10.0, 20_000.0])
    assert mean_distance_km(distances) == pytest.approx(20_020 / 3)  # pulled up by the far miss
    assert median_distance_km(distances) == pytest.approx(10.0)  # not
    with pytest.raises(ValueError):
        median_distance_km(np.array([]))


def test_geoscore_known_values():
    assert geoscore(0.0) == pytest.approx(5000.0)
    assert geoscore(GEOSCORE_DECAY_KM) == pytest.approx(5000.0 / np.e)
    assert geoscore(20_000.0) < 1.0  # the other side of the Earth
    far_to_near = geoscore(np.array([10_000.0, 1_000.0, 10.0]))
    assert np.all(np.diff(far_to_near) > 0)  # closer is better


def test_geoscore_is_less_hurt_by_one_far_miss_than_the_mean_distance():
    one_far_miss = np.array([10.0] * 9 + [20_000.0])
    always_off = np.full(10, 2_000.0)
    assert one_far_miss.mean() > always_off.mean()  # the mean distance prefers the second model
    assert geoscore(one_far_miss).mean() > geoscore(always_off).mean()  # the geoscore the first


def test_country_accuracy():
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
    values = {row.metric: row.value for row in rows}
    assert values == pytest.approx(
        {
            "country_acc": 1.0,
            "haversine_km_mean": 0.0,
            "haversine_km_median": 0.0,
            "geoscore_mean": 5000.0,
        }
    )
    np.testing.assert_allclose(distances, 0)


def test_a_nearly_flat_mixture_scores_log_4pi():
    flat = VmfMixture([1.0], [[10.0, 20.0]], [1e-6])
    nll = negative_log_likelihood(np.array([[-33.0, 140.0]]), [flat])
    assert nll[0] == pytest.approx(np.log(4 * np.pi), abs=1e-4)


def test_a_sharp_mixture_scores_better_at_its_centre_than_far_away():
    sharp = VmfMixture([1.0], [list(OSLO)], [kappa_from_km(100.0)])
    near, far = np.array([OSLO]), np.array([[-30.0, 150.0]])
    assert negative_log_likelihood(near, [sharp])[0] < np.log(4 * np.pi)
    assert negative_log_likelihood(far, [sharp])[0] > np.log(4 * np.pi)


def test_evaluate_predictions_adds_an_nll_row():
    emb = EmbeddingSet(
        ["a", "b"], np.zeros((2, 4)), [59.9, 48.9], [10.7, 2.3], ["NO", "FR"], ["val", "val"]
    )
    mix = VmfMixture([1.0], [[55.0, 8.0]], [20.0])
    preds = [Prediction(i, point=(55.0, 8.0), mixture=mix) for i in ("a", "b")]
    rows, _ = evaluate_predictions(emb, preds, "m", "val")
    assert {r.metric for r in rows} == {
        "haversine_km_mean",
        "haversine_km_median",
        "geoscore_mean",
        "nll",
        "localizability",
    }


def blob(kappa, centre=(59.9, 10.7)):
    return VmfMixture(weights=np.array([1.0]), mus=np.array([centre]), kappas=np.array([kappa]))


def test_uniform_density_gives_minus_log_four_pi():
    value = localizability([blob(1e-9)], n_samples=2000)[0]
    assert abs(value + np.log(4 * np.pi)) < 1e-3


def test_a_sharper_density_is_more_localizable():
    sharp, broad = localizability([blob(1e4), blob(10.0)], n_samples=2000)
    assert sharp > broad > -np.log(4 * np.pi)


def test_the_medoid_is_a_point_of_the_larger_group():
    group = np.array([[10.0, 10.0], [10.1, 10.0], [10.0, 10.1], [-50.0, 100.0]])
    assert sphere.haversine_km(sphere.medoid(group), np.array([10.0, 10.0])) < 20


def test_the_medoid_works_for_a_batch_and_with_weights():
    far = np.array([[-50.0, 100.0]])
    groups = np.stack([np.vstack([[[10.0, 10.0]] * 2, far]), np.vstack([far, [[5.0, 5.0]] * 2])])
    assert sphere.medoid(groups).shape == (2, 2)
    # two heavy points in the south decide where the medoid is
    points = np.array([[10.0, 10.0], [10.0, 11.0], [-50.0, 100.0]])
    assert np.allclose(sphere.medoid(points, np.array([1.0, 1.0, 100.0])), [-50.0, 100.0])


def test_the_distance_summary_has_median_mean_and_geoscore():
    km = np.array([0.0, 100.0, 1000.0])
    summary = distance_summary(km)
    assert summary["median_km"] == 100.0
    assert np.isclose(summary["mean_km"], 1100 / 3)
    assert np.isclose(summary["geoscore"], geoscore(km).mean())
