"""The flow model as explained model, on a tiny fake encoder and flow."""

import copy

import numpy as np
import pytest
import torch
from torch import nn

from g07.explain import (
    GeoLocator,
    attribute,
    cue_deletion,
    evaluate_maps,
    flow_predictions,
    log_density,
    to_xyz,
)
from g07.explain.flow import second_location
from g07.interfaces import EmbeddingSet
from g07.location import sphere
from g07.location.flow_matching import VelocityNet, flow_log_density


def fake_flow():
    torch.manual_seed(0)
    return VelocityNet(cond_dim=512, hidden=(32, 32)).eval().requires_grad_(False)


def fake_locator():
    torch.manual_seed(1)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 512))
    return GeoLocator(fake_flow(), encoder, ode_steps=8).eval().requires_grad_(False)


@pytest.fixture
def points():
    rng = np.random.default_rng(0)
    cond = rng.normal(size=(6, 512)).astype(np.float32)
    latlon = np.column_stack((rng.uniform(-60, 70, 6), rng.uniform(-180, 180, 6)))
    return cond, latlon


def test_log_density_equals_the_numpy_version(points):
    cond, latlon = points
    flow = fake_flow()
    ref = flow_log_density(flow, cond, latlon, steps=50)
    mine = log_density(flow, torch.tensor(cond), to_xyz(latlon), steps=50)
    np.testing.assert_allclose(mine.numpy(), ref, atol=1e-4)


def test_log_density_gradient_matches_finite_differences(points):
    cond, latlon = points
    flow = copy.deepcopy(fake_flow()).double()
    c = torch.tensor(cond, dtype=torch.float64, requires_grad=True)
    x = torch.tensor(sphere.latlon_to_xyz(latlon))
    (grad,) = torch.autograd.grad(log_density(flow, c, x, steps=8).sum(), c)

    eps = 1e-5
    plus, minus = c.detach().clone(), c.detach().clone()
    plus[0, 3] += eps
    minus[0, 3] -= eps
    fd = (log_density(flow, plus, x, 8)[0] - log_density(flow, minus, x, 8)[0]) / (2 * eps)
    assert grad[0, 3].item() == pytest.approx(fd.item(), rel=1e-4, abs=1e-9)


def test_one_location_for_all_rows(points):
    cond, latlon = points
    flow = fake_flow()
    one = log_density(flow, torch.tensor(cond), to_xyz(latlon[0]), steps=4)
    many = log_density(flow, torch.tensor(cond), to_xyz(latlon[[0] * 6]), steps=4)
    torch.testing.assert_close(one, many)


@pytest.mark.parametrize("method", ["grad", "smoothgrad", "ig", "shapley"])
def test_every_method_explains_a_location(method, points):
    _, latlon = points
    torch.manual_seed(2)
    images = torch.rand(2, 3, 224, 224)
    options = {"smoothgrad": {"n": 2}, "ig": {"steps": 4}, "shapley": {"n_perm": 2, "grid": 4}}
    maps, targets = attribute(
        fake_locator(), images, targets=to_xyz(latlon[:2]), method=method, **options.get(method, {})
    )
    assert maps.shape == (2, 16, 16)
    assert np.isfinite(maps).all()
    assert targets.shape == (2, 3)


def test_ig_completeness_for_the_flow(points):
    from g07.explain import baseline_images, integrated_gradients

    _, latlon = points
    model = fake_locator()
    # ReLU makes the divergence jump, so the ODE estimate of log p has small jumps that IG
    # cannot see; with a smooth activation completeness must hold tightly
    layers = model.flow.net.net
    for k, layer in enumerate(layers):
        if isinstance(layer, nn.ReLU):
            layers[k] = nn.Tanh()
    torch.manual_seed(3)
    images = torch.rand(2, 3, 224, 224)
    targets = to_xyz(latlon[:2])
    # pixel maps: the patch maps are means over 14 x 14 pixels
    heat, _ = integrated_gradients(model, images, targets=targets, steps=64)
    with torch.no_grad():
        delta = model.score(images, targets) - model.score(baseline_images(images)[1], targets)
    np.testing.assert_allclose(heat.sum(axis=(1, 2)), delta.numpy(), rtol=0.01, atol=1e-6)


def test_curves_are_relative_to_the_full_image(points):
    _, latlon = points
    model = fake_locator()
    torch.manual_seed(4)
    images = torch.rand(2, 3, 224, 224)
    targets = to_xyz(latlon[:2])
    maps = {"grad": attribute(model, images, targets=targets, method="grad")[0]}
    table, curves, fractions = evaluate_maps(model, images, maps, targets, step=64, n_random=1)
    assert set(table.method) == {"grad", "random"}
    # log p - log p_full: 0 for the untouched image
    np.testing.assert_allclose(curves["grad"]["deletion"][:, 0], 0, atol=1e-5)
    np.testing.assert_allclose(curves["grad"]["insertion"][:, -1], 0, atol=1e-5)


def test_cue_deletion_with_the_flow(points):
    _, latlon = points
    region = np.zeros((224, 224), dtype=bool)
    region[:56, :56] = True
    rows = cue_deletion(
        fake_locator(), torch.rand(3, 224, 224), to_xyz(latlon[0]), {"sign": region}
    )
    assert rows[0]["label"] == "sign" and np.isfinite(rows[0]["effect"])


def test_flow_predictions_and_second_location(points):
    cond, latlon = points
    emb = EmbeddingSet(
        ids=[str(i) for i in range(6)],
        embeddings=cond,
        lat=latlon[:, 0],
        lon=latlon[:, 1],
        country=["NO"] * 6,
        split=["test"] * 6,
    )
    flow = fake_flow()
    df = flow_predictions(flow, emb, n_samples=8)
    assert list(df.id) == emb.ids
    assert df.correct.dtype == bool
    assert (df.alt_km >= 0).all()
    assert (df.error_km >= 0).all()
    # the net is not moved to the CPU or changed
    assert next(flow.parameters()).device.type == "cpu"

    samples = np.array([[0.0, 0.0], [0.5, 0.5], [40.0, 100.0], [41.0, 101.0], [40.5, 100.5]])
    alt = second_location(samples, (0.0, 0.0), min_km=2000)
    assert sphere.haversine_km(alt, np.array([0.0, 0.0])) > 2000
