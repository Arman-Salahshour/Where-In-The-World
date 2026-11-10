import numpy as np
import torch

from g07.interfaces import EmbeddingSet
from g07.location.model import flow_matching
from g07.location.model.flow_matching import (
    FlowConfig,
    FlowPredictor,
    SamplingConfig,
    fit,
    kappa,
    path_sample,
)


def places(n, seed):
    """Two places far apart, each with its own embedding."""
    rng = np.random.default_rng(seed)
    which = rng.integers(0, 2, n)
    latlon = np.array([[59.9, 10.7], [-33.9, 151.2]])[which]
    embeddings = np.eye(8)[which] + 0.05 * rng.normal(size=(n, 8))
    return EmbeddingSet(
        ids=[f"img{seed}_{i}" for i in range(n)],
        embeddings=embeddings.astype(np.float32),
        lat=latlon[:, 0].astype(np.float32),
        lon=latlon[:, 1].astype(np.float32),
        country=[""] * n,
        split=["train"] * n,
    )


def test_the_schedule_goes_from_0_to_1():
    level = kappa(torch.linspace(0, 1, 101))
    assert abs(level[0]) < 1e-6 and abs(level[-1] - 1) < 1e-6
    assert (level[1:] > level[:-1]).all()


def test_the_path_starts_at_the_location_ends_at_the_noise_and_the_velocity_is_its_slope():
    generator = torch.Generator().manual_seed(0)
    x0 = torch.nn.functional.normalize(
        torch.randn(50, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    noise = torch.nn.functional.normalize(
        torch.randn(50, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    ones = torch.ones(50, dtype=torch.float64)

    start, _, _ = path_sample(x0, noise, 0 * ones)
    end, _, _ = path_sample(x0, noise, ones)
    assert torch.allclose(start, x0, atol=1e-6) and torch.allclose(end, noise, atol=1e-6)

    t, h = 0.3 * ones, 1e-6
    x_t, velocity, _ = path_sample(x0, noise, t)
    ahead, _, _ = path_sample(x0, noise, t + h)
    assert torch.allclose(x_t.norm(dim=-1), ones, atol=1e-9)
    assert torch.allclose((x_t * velocity).sum(-1), 0 * ones, atol=1e-9)  # tangent
    assert torch.allclose((ahead - x_t) / h, velocity, atol=1e-4)


def test_it_learns_where_each_embedding_belongs_and_saves_and_loads(tmp_path):
    config = FlowConfig(
        width=64, depth=2, batch_size=128, epochs=40, warmup_steps=20, lr=2e-3, ema=0.95
    )
    model, history = fit(places(2000, 0), places(200, 1), config, device="cpu")
    assert len(history) == 40 and history[-1]["val_loss"] < history[0]["val_loss"]
    assert history[-1]["val_median_km"] < 300

    quick = SamplingConfig(n_samples=8, steps=8, density_steps=8)
    scores = flow_matching.score(model, places(30, 4), "cpu", quick, config, density_images=10)
    assert set(scores) == {"median_km", "mean_km", "geoscore", "nll"}

    flow_matching.save(model, tmp_path / "net.pt")
    test = places(20, 2)
    one = FlowPredictor(model, config, SamplingConfig(n_samples=8), device="cpu").predict(
        test.embeddings, test.ids
    )
    two = FlowPredictor(
        flow_matching.load(tmp_path / "net.pt"), config, SamplingConfig(n_samples=8), device="cpu"
    )
    two = two.predict(test.embeddings, test.ids)
    assert [p.point for p in one] == [p.point for p in two]
    assert one[0].samples.shape == (8, 2)


def random_net(seed=0):
    """A network with nonzero weights, so the flow moves points."""
    torch.manual_seed(seed)
    net = flow_matching.FlowNet(8, 32, 2)
    for parameter in net.parameters():
        parameter.data.normal_(0, 0.05)
    return net.eval()


def test_the_untrained_flow_has_the_uniform_density():
    net = flow_matching.FlowNet(8, 16, 1).eval()
    points = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    with torch.no_grad():
        found = flow_matching.log_density(net, torch.randn(5, 8), points, steps=4)
    assert torch.allclose(found, torch.full((5,), -np.log(4 * np.pi)), atol=1e-5)


def test_the_density_integrates_to_one_over_the_globe():
    n = 5000
    i = torch.arange(n) + 0.5  # an even grid of points on the sphere
    z = 1 - 2 * i / n
    ring = (1 - z**2).sqrt()
    phi = np.pi * (1 + 5**0.5) * i
    points = torch.stack([ring * phi.cos(), ring * phi.sin(), z], dim=-1)
    with torch.no_grad():
        logp = flow_matching.log_density(
            random_net(), torch.randn(1, 8).repeat(n, 1), points, steps=16
        )
    assert abs(logp.exp().sum().item() * 4 * np.pi / n - 1) < 0.02


def test_a_sample_gets_the_same_log_density_as_the_density_function():
    net, embeddings = random_net(), torch.randn(2, 8)
    with torch.no_grad():
        samples, logp = flow_matching.sample_with_log_density(net, embeddings, n=3, steps=32)
        again = flow_matching.log_density(
            net, embeddings.repeat_interleave(3, dim=0), samples.reshape(-1, 3), steps=32
        )
    assert torch.allclose(again, logp.reshape(-1), atol=0.05)


def test_the_predictor_gives_log_densities_and_localizability():
    test = places(6, 3)
    predictor = FlowPredictor(
        random_net(), sampling=SamplingConfig(n_samples=4, density_steps=8), device="cpu"
    )
    log_p = predictor.log_density(test.embeddings, np.column_stack([test.lat, test.lon]))
    localizability = predictor.localizability(test.embeddings)
    assert log_p.shape == localizability.shape == (6,) and np.isfinite(log_p).all()
    untrained = FlowPredictor(flow_matching.FlowNet(8, 16, 1), device="cpu")
    assert np.allclose(untrained.localizability(test.embeddings), -np.log(4 * np.pi), atol=1e-4)
