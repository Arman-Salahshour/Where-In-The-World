"""Integrated Gradients and Shapley values on tiny fake models with known answers."""

import numpy as np
import pytest
import torch
from torch import nn

from g07.explain import (
    GeoClassifier,
    attribute,
    attribute_loader,
    baseline_images,
    integrated_gradients,
    regions_to_patches,
    shapley,
)

COUNTRIES = ["NO", "SE", "FI"]


def linear_model():
    """Linear in the pixels: IG is exact for any number of steps, Shapley values are additive."""
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 16))
    model = GeoClassifier(nn.Linear(16, len(COUNTRIES)), encoder, COUNTRIES)
    return model.eval().requires_grad_(False)


def nonlinear_model():
    """Regions interact through the ReLU, so Shapley values are not just region contributions."""
    torch.manual_seed(0)
    encoder = nn.Sequential(
        nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 16), nn.ReLU(), nn.Linear(16, 16)
    )
    model = GeoClassifier(nn.Linear(16, len(COUNTRIES)), encoder, COUNTRIES)
    return model.eval().requires_grad_(False)


def logit_gap(model, images, targets):
    """logit(image) - logit(blurred image) of the target class."""
    _, blurred = baseline_images(images)
    rows = torch.arange(len(images))
    with torch.no_grad():
        return (model(images)[rows, targets] - model(blurred)[rows, targets]).numpy()


@pytest.fixture
def images():
    torch.manual_seed(1)
    return torch.rand(5, 3, 224, 224)


def test_ig_adds_up_to_the_logit_gap(images):
    model = linear_model()
    heat, targets = integrated_gradients(model, images, steps=4)
    assert heat.shape == (5, 224, 224)
    assert torch.equal(targets, model(images).argmax(dim=1))
    assert np.allclose(heat.sum(axis=(1, 2)), logit_gap(model, images, targets), atol=1e-4)


def test_ig_explains_the_given_class(images):
    targets = torch.tensor([2, 2, 1, 0, 1])
    heat, out = integrated_gradients(linear_model(), images, targets=targets, steps=2)
    assert torch.equal(out, targets)
    assert np.allclose(heat.sum(axis=(1, 2)), logit_gap(linear_model(), images, out), atol=1e-4)


def test_shapley_values_add_up_to_the_logit_gap(images):
    model = nonlinear_model()
    values, targets = shapley(model, images[:2], n_perm=3, grid=4)
    assert values.shape == (2, 4, 4)
    assert np.allclose(values.sum(axis=(1, 2)), logit_gap(model, images[:2], targets), atol=1e-4)


def test_shapley_on_a_linear_model_gives_region_contributions(images):
    model = linear_model()
    x = images[:1]
    values, targets = shapley(model, x, n_perm=2, grid=4)

    # linear model: the value of a region is its gradient x (image - blurred), summed
    _, blurred = baseline_images(x)
    x_grad = x.clone().requires_grad_(True)
    (grads,) = torch.autograd.grad(model(x_grad)[0, int(targets[0])], x_grad)
    contrib = (grads * (x - blurred)).sum(dim=1)[0]
    expected = contrib.view(4, 56, 4, 56).sum(dim=(1, 3)).numpy()
    assert np.allclose(values[0], expected, atol=1e-4)


def test_shapley_is_seeded(images):
    a, _ = shapley(nonlinear_model(), images[:1], n_perm=2, grid=4, seed=0)
    b, _ = shapley(nonlinear_model(), images[:1], n_perm=2, grid=4, seed=0)
    assert np.array_equal(a, b)


def test_regions_to_patches_keeps_the_total():
    values = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    patches = regions_to_patches(values)
    assert patches.shape == (2, 16, 16)
    assert np.allclose(patches.sum(axis=(1, 2)), values.sum(axis=(1, 2)))
    assert patches[0, 2, 3] == patches[0, 3, 2] == values[0, 1, 1] / 4


@pytest.mark.parametrize("method, kwargs", [("ig", {"steps": 2}), ("shapley", {"n_perm": 1})])
def test_attribute_gives_patch_maps_for_ig_and_shapley(images, method, kwargs):
    maps, targets = attribute(linear_model(), images, method=method, **kwargs)
    assert maps.shape == (5, 16, 16) and np.isfinite(maps).all()
    assert targets.shape == (5,)


def test_attribute_loader_uses_the_given_targets(images):
    targets = torch.tensor([2, 0, 1, 1, 0])
    batches = [(images[:3],), (images[3:],)]
    maps, out_images, out_targets = attribute_loader(linear_model(), batches, targets=targets)
    assert maps.shape == (5, 16, 16)
    assert torch.equal(out_images, images)
    assert torch.equal(out_targets, targets)
