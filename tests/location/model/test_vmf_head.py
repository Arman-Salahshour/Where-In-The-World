import numpy as np
import torch

from g07.interfaces import EmbeddingSet
from g07.location import sphere, vmf
from g07.location.model import vmf_head
from g07.location.model.vmf_head import VmfConfig, VmfPredictor, fit, mixture_log_density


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


def test_the_torch_density_matches_the_numpy_one():
    rng = np.random.default_rng(0)
    weights = np.array([0.5, 0.3, 0.2])
    centres = sphere.sample_uniform(3, rng)
    kappas = np.array([5.0, 80.0, 900.0])
    points = sphere.sample_uniform(7, rng)

    expected = vmf.vmf_mixture_logpdf(points, weights, centres, kappas)
    found = mixture_log_density(
        torch.tensor(np.log(weights), dtype=torch.float64)[None],
        torch.tensor(sphere.latlon_to_xyz(centres))[None],
        torch.tensor(kappas)[None],
        torch.tensor(sphere.latlon_to_xyz(points))[None],
    )
    assert np.allclose(found[0].numpy(), expected, atol=1e-6)


def test_fit_learns_the_map_and_the_predictor_gives_a_density():
    train, val = world(4000, 0), world(500, 1)
    config = VmfConfig(k=3, width=64, epochs=15, batch_size=128, lr=3e-3)
    model, history = fit(train, val, config, device="cpu")
    assert min(row["val_nll"] for row in history) < 1.0  # a uniform density scores 2.53

    predictions = VmfPredictor(model, n_samples=10).predict(val.embeddings[:3], val.ids[:3])
    assert [p.image_id for p in predictions] == val.ids[:3]
    for p in predictions:
        assert -90 <= p.point[0] <= 90 and -180 <= p.point[1] <= 180
        assert abs(p.mixture.weights.sum() - 1) < 1e-6 and (p.mixture.kappas >= 1).all()
        assert p.samples.shape == (10, 2)


def test_a_saved_model_predicts_the_same(tmp_path):
    val = world(50, 1)
    model, _ = fit(world(200, 0), val, VmfConfig(k=2, width=16, epochs=1), device="cpu")
    vmf_head.save(model, tmp_path / "head.pt")
    saved = VmfPredictor(vmf_head.load(tmp_path / "head.pt"), n_samples=1)
    original = VmfPredictor(model, n_samples=1)
    for a, b in zip(
        saved.predict(val.embeddings, val.ids),
        original.predict(val.embeddings, val.ids),
        strict=True,
    ):
        assert a.point == b.point and np.allclose(a.mixture.weights, b.mixture.weights)
