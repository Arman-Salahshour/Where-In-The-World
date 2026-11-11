import numpy as np
import torch

from g07.interfaces import EmbeddingSet
from g07.location import sphere
from g07.location.model import coordinate_regressor
from g07.location.model.coordinate_regressor import (
    RegressorConfig,
    RegressorPredictor,
    chord_loss,
    fit,
)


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


def test_loss_grows_with_the_distance():
    target = torch.tensor([[1.0, 0.0, 0.0]])
    near = torch.tensor([[np.cos(0.1), np.sin(0.1), 0.0]], dtype=torch.float32)
    far = torch.tensor([[np.cos(1.0), np.sin(1.0), 0.0]], dtype=torch.float32)
    assert chord_loss(target, target) < 1e-3
    assert abs(chord_loss(near, target).item() - 0.1) < 1e-3  # a small chord is the angle
    assert chord_loss(near, target) < chord_loss(far, target)


def test_fit_learns_the_map_and_the_predictor_gives_points():
    train, val = world(4000, 0), world(500, 1)
    config = RegressorConfig(width=64, epochs=15, batch_size=128, lr=3e-3)
    model, history = fit(train, val, config, device="cpu")
    assert min(row["val_median_km"] for row in history) < 1500  # a random guess is 10,000 km off

    predictions = RegressorPredictor(model).predict(val.embeddings[:3], val.ids[:3])
    assert [p.image_id for p in predictions] == val.ids[:3]
    assert all(-90 <= p.point[0] <= 90 and -180 <= p.point[1] <= 180 for p in predictions)


def test_a_saved_model_predicts_the_same(tmp_path):
    val = world(50, 1)
    model, _ = fit(world(200, 0), val, RegressorConfig(width=16, epochs=1), device="cpu")
    coordinate_regressor.save(model, tmp_path / "coordinate_regressor.pt")
    saved = RegressorPredictor(coordinate_regressor.load(tmp_path / "coordinate_regressor.pt"))
    original = RegressorPredictor(model)
    assert saved.predict(val.embeddings, val.ids) == original.predict(val.embeddings, val.ids)
