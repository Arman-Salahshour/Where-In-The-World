"""Flow matching on the sphere: the training pairs are geometrically right, a tiny flow learns."""

# This file is created in help with a LLM

import numpy as np
import torch

from g07 import sphere
from g07.location.flow_matching import fit_flow, path_sample, sample_flow, uniform_sphere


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
    latlon = np.stack([sphere.sample_vmf(centres[k], 2000.0, 1, rng)[0] for k in labels])
    net = fit_flow(np.eye(3)[labels], latlon, hidden=(64, 64), steps=800, batch_size=256)

    for k in range(3):
        samples = sample_flow(net, np.tile(np.eye(3)[k], (200, 1)))
        # uniform noise would have a median distance of about 10000 km
        assert np.median(sphere.haversine_km(samples, centres[k])) < 1000
