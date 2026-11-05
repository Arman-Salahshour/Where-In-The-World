"""Explainability pipeline (B1) on a tiny fake model: no GeoCLIP, no DINO, no downloads."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import g07.interfaces as I
from g07.explain import (
    GeoClassifier,
    attribute,
    deletion_insertion,
    get_patches,
    patch_ranking,
    random_baseline,
    run_pipeline,
    saliency,
    smoothgrad,
    step_mask,
    target_probs,
)

COUNTRIES = ["NO", "SE", "FI"]


def fake_model():
    """Tiny stand-in for GeoClassifier: (B, 3, 224, 224) -> 3 logits, frozen weights."""
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 16))
    model = GeoClassifier(nn.Linear(16, len(COUNTRIES)), encoder, COUNTRIES)
    return model.eval().requires_grad_(False)


def fake_detector(image, image_id):
    """Stand-in for detect_cues: one sign box in the top-left corner of the original image."""
    width, height = image.size
    box = I.Box((0, 0, width / 4, height / 4), "sign", 0.9, source="fake")
    return I.ImageBoxes(image_id, width, height, [box])


@pytest.fixture
def images():
    torch.manual_seed(1)
    return torch.rand(5, 3, 224, 224)


def test_saliency_gives_one_nonnegative_map_per_image(images):
    model = fake_model()
    heatmaps, targets = saliency(model, images)
    assert heatmaps.shape == (5, 224, 224)
    assert np.isfinite(heatmaps).all() and (heatmaps >= 0).all() and heatmaps.max() > 0
    assert torch.equal(targets, model(images).argmax(dim=1))
    with pytest.raises(ValueError):
        saliency(model, images, method="unknown")


def test_smoothgrad_without_noise_equals_saliency(images):
    model = fake_model()
    heat, targets = saliency(model, images)
    smooth, smooth_targets = smoothgrad(model, images, n=1, sigma=0)
    assert np.allclose(heat, smooth, rtol=1e-4, atol=1e-6 * heat.max())
    assert torch.equal(targets, smooth_targets)


def test_patch_maps_are_patch_means(images):
    heat, _ = saliency(fake_model(), images)
    maps = get_patches(heat)
    assert maps.shape == (5, 16, 16)
    # patch (row 3, col 5) covers pixel rows 42:56, cols 70:84
    assert np.isclose(maps[0, 3, 5], heat[0, 42:56, 70:84].mean())


@pytest.mark.parametrize("method", ["grad", "grad_x_input", "smoothgrad"])
def test_attribute_gives_patch_maps(images, method):
    kwargs = {"n": 2} if method == "smoothgrad" else {}
    maps, targets = attribute(fake_model(), images, method=method, **kwargs)
    assert maps.shape == (5, 16, 16) and np.isfinite(maps).all()
    assert targets.shape == (5,)
    with pytest.raises(ValueError):
        attribute(fake_model(), images, method="unknown")


def test_patch_ranking_rejects_pixel_maps():
    with pytest.raises(ValueError):
        patch_ranking(np.zeros((224, 224), dtype=np.float32))


def test_patch_ranking_and_step_masks():
    heatmap = np.zeros((224, 224), dtype=np.float32)
    heatmap[0:14, 14:28] = 1.0
    # patch_ranking takes patch maps: pool the pixel map first
    rank = patch_ranking(get_patches(heatmap[None])[0])
    assert rank[1] == 0 and sorted(rank.tolist()) == list(range(256))

    masks, fractions = step_mask(rank, step=8)
    assert masks.shape == (33, 1, 224, 224)
    assert not masks[0].any() and masks[-1].all()
    assert torch.allclose(masks.float().mean(dim=(1, 2, 3)), fractions)
    # the first step covers the most important patch
    assert masks[1, 0, 0:14, 14:28].all()


def test_curves_start_and_end_at_the_right_images(images):
    model = fake_model()
    heatmaps, targets = saliency(model, images[:1])
    image, target = images[0], targets[0]
    result = deletion_insertion(model, image, get_patches(heatmaps)[0], target)

    original = target_probs(model, image[None], target)[0]
    black = target_probs(model, torch.zeros_like(image)[None], target)[0]
    assert result["deletion_probs"][0] == pytest.approx(original, abs=1e-5)
    assert result["deletion_probs"][-1] == pytest.approx(black, abs=1e-5)
    assert result["insertion_probs"][-1] == pytest.approx(original, abs=1e-5)
    assert 0 <= result["auc_del"] <= 1 and 0 <= result["auc_ins"] <= 1

    rand = random_baseline(model, image, target, n_seeds=2)
    assert rand["deletion_probs"].shape == result["deletion_probs"].shape


def test_pipeline_on_five_images_writes_figures_boxes_and_results(images, tmp_path):
    ids = [f"img{i}" for i in range(5)]
    originals = [Image.new("RGB", (320, 240), (90, 120, 160)) for _ in ids]

    table = run_pipeline(
        fake_model(),
        images,
        ids,
        tmp_path,
        n_random=1,
        step=64,
        detect=fake_detector,
        originals=originals,
    )

    assert list(table["id"]) == ids
    for i in ids:
        assert (tmp_path / "figures" / f"{i}.png").stat().st_size > 0
        assert (tmp_path / "figures" / f"{i}_cues.png").stat().st_size > 0
    assert (tmp_path / "auc.csv").exists()
    boxes = I.load_boxes(tmp_path / "boxes.json")
    assert [b.image_id for b in boxes] == ids and boxes[0].boxes[0].label == "sign"
    _, rows = I.read_results(tmp_path / "results.json")
    assert {r.metric for r in rows} >= {"auc_del_mean", "auc_ins_mean"}


def test_pipeline_needs_originals_for_the_detector(images, tmp_path):
    with pytest.raises(ValueError):
        run_pipeline(fake_model(), images, list("abcde"), tmp_path, detect=fake_detector)
