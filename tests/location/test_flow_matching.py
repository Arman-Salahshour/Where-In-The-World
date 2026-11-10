"""Flow matching on the sphere: the training pairs are geometrically right, a tiny flow learns."""

# This file is created in help with a LLM

import numpy as np
import torch

from g07.location import sphere, vmf
from g07.location.flow_matching import (
    FlowPredictor,
    VelocityNet,
    fit_flow,
    flow_log_density,
    medoid,
    path_sample,
    sample_flow,
    uniform_sphere,
)


def test_training_pairs_follow_the_geodesic():
    rng = np.random.default_rng(0)
    x0, x1 = uniform_sphere(50, rng), uniform_sphere(50, rng)
    t = rng.uniform(0.05, 0.95, 50)
    xt, ut = path_sample(x0, x1, t)

    assert np.allclose(np.linalg.norm(xt, axis=1), 1.0)  # a unit vector
    assert np.abs((xt * ut).sum(-1)).max() < 1e-8  # the velocity is tangent
    angle = np.linalg.norm(sphere.log_map(x0, x1), axis=-1)
    assert np.allclose(np.linalg.norm(ut, axis=1), angle)  # the speed is the angle to cover

    h = 1e-6  # the velocity is the derivative of the path
    ahead = sphere.latlon_to_xyz(sphere.geodesic(x0, x1, t + h))
    behind = sphere.latlon_to_xyz(sphere.geodesic(x0, x1, t - h))
    assert np.allclose((ahead - behind) / (2 * h), ut, atol=1e-5)


def test_flow_learns_where_each_condition_puts_its_samples():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    centres = np.array([[59.9, 10.7], [35.7, 139.7], [-22.9, -43.2]])
    labels = rng.integers(3, size=1500)
    latlon = np.stack([vmf.sample_vmf(centres[k], 2000.0, 1, rng)[0] for k in labels])
    net = fit_flow(np.eye(3)[labels], latlon, hidden=(64, 64), steps=800, batch_size=256)

    for k in range(3):
        samples = sample_flow(net, np.tile(np.eye(3)[k], (200, 1)))
        # uniform noise would have a median distance of about 10000 km
        assert np.median(sphere.haversine_km(samples, centres[k])) < 1000


def test_predictor_returns_samples_and_a_point_that_is_one_of_them():
    torch.manual_seed(0)
    net = VelocityNet(cond_dim=4, hidden=(8,))  # untrained, only the shapes matter here
    predictor = FlowPredictor(net, n_samples=7, steps=3, images_per_batch=2)
    embeddings = np.random.default_rng(0).normal(size=(5, 4))

    predictions = predictor.predict(embeddings, [f"img{i}" for i in range(5)])

    assert [p.image_id for p in predictions] == [f"img{i}" for i in range(5)]
    assert all(p.samples.shape == (7, 2) for p in predictions)
    assert all(any(np.allclose(p.point, s, atol=1e-4) for s in p.samples) for p in predictions)


def test_medoid_ignores_an_outlier():
    cluster = np.array([[10.0, 10.0], [10.5, 10.2], [9.8, 9.9], [10.1, 10.4]])
    samples = np.vstack([cluster, [[-40.0, 100.0]]])
    assert np.allclose(
        sphere.haversine_km(np.array(medoid(samples)), cluster.mean(axis=0)), 0, atol=100
    )


class RotationField:
    """A flow that only turns the globe around the z axis: it spreads nothing out."""

    def __call__(self, x, t, cond):
        return torch.stack([-x[:, 1], x[:, 0], torch.zeros_like(x[:, 0])], dim=-1)


def test_a_rotation_keeps_the_density_uniform():
    points = np.array([[10.0, 20.0], [-60.0, 100.0], [80.0, -170.0]])
    log_density = flow_log_density(RotationField(), np.zeros((3, 1)), points, steps=20)
    assert np.allclose(log_density, -np.log(4 * np.pi), atol=1e-5)


def test_flow_density_matches_the_true_density_and_integrates_to_one():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    centre, kappa = np.array([40.0, 10.0]), 8.0  # a wide blob, easy to learn
    latlon = vmf.sample_vmf(centre, kappa, 3000, rng)
    net = fit_flow(np.zeros((3000, 1)), latlon, hidden=(64, 64), steps=2500, batch_size=256)

    test_points = vmf.sample_vmf(centre, kappa, 300, rng)
    got = flow_log_density(net, np.zeros((300, 1)), test_points, steps=50)
    want = vmf.vmf_logpdf(test_points, centre, kappa)
    assert np.abs(got - want).mean() < 0.2

    lat, lon = np.meshgrid(np.arange(-87.5, 90, 5.0), np.arange(-177.5, 180, 5.0), indexing="ij")
    grid = np.stack([lat.ravel(), lon.ravel()], axis=-1)
    area = np.cos(np.radians(grid[:, 0])) * np.radians(5.0) ** 2  # steradians of each cell
    density = np.exp(flow_log_density(net, np.zeros((len(grid), 1)), grid, steps=50))
    assert abs((density * area).sum() - 1.0) < 0.1
