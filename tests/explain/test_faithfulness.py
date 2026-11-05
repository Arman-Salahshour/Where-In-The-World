"""A5 evaluation and A6 sanity checks on a tiny fake model."""

import numpy as np
import pytest
import torch
from torch import nn

from g07.explain import (
    GeoClassifier,
    bootstrap_ci,
    class_sensitivity,
    evaluate_maps,
    load_maps,
    mean_map_similarity,
    save_maps,
    spearman,
    summarize,
    top_classes,
)

COUNTRIES = ["NO", "SE", "FI"]


def fake_model():
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 16))
    model = GeoClassifier(nn.Linear(16, len(COUNTRIES)), encoder, COUNTRIES)
    return model.eval().requires_grad_(False)


@pytest.fixture
def images():
    torch.manual_seed(1)
    return torch.rand(4, 3, 224, 224)


def test_top_classes_starts_with_the_prediction(images):
    model = fake_model()
    classes = top_classes(model, images, k=2, chunk=3)
    assert classes.shape == (4, 2)
    assert torch.equal(classes[:, 0], model(images).argmax(dim=1))
    assert (classes[:, 0] != classes[:, 1]).all()


def test_evaluate_maps_gives_one_row_per_image_and_method(images):
    model = fake_model()
    targets = top_classes(model, images, k=1)[:, 0]
    rng = np.random.default_rng(0)
    maps = {"grad": rng.random((4, 16, 16)), "ig": rng.normal(size=(4, 16, 16))}

    table, curves, fractions = evaluate_maps(model, images, maps, targets, step=64, n_random=1)
    assert len(table) == 4 * 3
    assert set(table.method) == {"grad", "ig", "random"}
    assert np.allclose(table.del_norm, table.auc_del / table.p_full)
    assert fractions.shape == (5,)
    assert curves["ig"]["deletion"].shape == (4, 5)
    # normalised curves start (deletion) and end (insertion) at the full image: 1
    assert np.allclose(curves["grad"]["deletion"][:, 0], 1, atol=1e-5)
    assert np.allclose(curves["grad"]["insertion"][:, -1], 1, atol=1e-5)

    table["correct"] = table["index"] % 2 == 0
    summary = summarize(table)
    assert set(summary.group) == {"all", "correct", "wrong"}
    assert "del_norm_vs_random" in set(summary.metric)
    assert summary.loc[summary.group == "all", "n"].eq(4).all()


def test_bootstrap_ci_of_a_constant_is_the_constant():
    assert bootstrap_ci([0.3] * 10) == pytest.approx((0.3, 0.3, 0.3))


def test_saved_maps_are_only_loaded_for_the_same_ids(tmp_path):
    path = tmp_path / "maps_grad.npz"
    maps = np.ones((2, 16, 16), dtype=np.float32)
    save_maps(path, ["1", "2"], maps, np.array([0, 1]))
    assert np.array_equal(load_maps(path, ["1", "2"]), maps)
    assert load_maps(path, ["2", "1"]) is None
    assert load_maps(tmp_path / "missing.npz", ["1"]) is None


def test_sanity_correlations():
    rng = np.random.default_rng(0)
    a = rng.random((16, 16))
    assert spearman(a, a) == pytest.approx(1)
    assert spearman(a, -a) == pytest.approx(-1)

    # identical maps: every map equals the mean map
    assert np.allclose(mean_map_similarity(np.stack([a, a, a])), 1)
    assert class_sensitivity(np.stack([a, a]), np.stack([a, -a])) == pytest.approx([1, -1])
