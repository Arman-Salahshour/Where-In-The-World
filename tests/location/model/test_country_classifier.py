import numpy as np

from g07.interfaces import EmbeddingSet
from g07.location.model import country_classifier
from g07.location.model.country_classifier import ClassifierConfig, ClassifierPredictor, fit

CODES = ["NO", "DE", "FR", "US"]


def world(n, seed):
    """Images whose embedding is a noisy blob around the centre of their country."""
    rng = np.random.default_rng(seed)
    centres = np.random.default_rng(123).normal(size=(len(CODES), 16))
    labels = rng.integers(len(CODES), size=n)
    embeddings = centres[labels] + 0.3 * rng.normal(size=(n, 16))
    return EmbeddingSet(
        ids=[f"img{seed}_{i}" for i in range(n)],
        embeddings=embeddings.astype(np.float32),
        lat=np.zeros(n, dtype=np.float32),
        lon=np.zeros(n, dtype=np.float32),
        country=[CODES[i] for i in labels],
        split=["train"] * n,
    )


def test_fit_learns_the_countries_and_the_predictor_gives_probabilities():
    train, val = world(1000, 0), world(200, 1)
    model, history = fit(
        train, val, ClassifierConfig(width=32, epochs=10, batch_size=64, lr=3e-3), device="cpu"
    )
    assert max(row["val_accuracy"] for row in history) > 0.95  # chance is 0.25

    predictions = ClassifierPredictor(model).predict(val.embeddings[:3], val.ids[:3])
    assert [p.image_id for p in predictions] == val.ids[:3]
    for p in predictions:
        assert set(p.country_probs) == set(CODES)
        assert abs(sum(p.country_probs.values()) - 1) < 1e-4


def test_balance_weights_rare_countries_more():
    labels = np.array([0] * 90 + [1] * 10)
    weights = country_classifier._class_weights(labels, 2, balance=1.0)
    assert weights[1] > weights[0]
    assert abs(float((weights[labels]).mean()) - 1) < 1e-5  # the average image still weighs 1


def test_a_saved_model_predicts_the_same(tmp_path):
    val = world(50, 1)
    model, _ = fit(world(200, 0), val, ClassifierConfig(width=16, epochs=1), device="cpu")
    country_classifier.save(model, tmp_path / "classifier.pt")
    saved = ClassifierPredictor(country_classifier.load(tmp_path / "classifier.pt"))
    assert saved.predict(val.embeddings, val.ids) == ClassifierPredictor(model).predict(
        val.embeddings, val.ids
    )
