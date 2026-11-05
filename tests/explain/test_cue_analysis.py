"""A7 cue shares and cue deletion, A8 annotations and agreement (fake model, no downloads)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from g07.explain import (
    GeoClassifier,
    agreement,
    cue_deletion,
    cue_shares,
    pixel_map,
    pointing_hit,
    summarize_cues,
)
from g07.explain.annotate import add_annotation, human_region, load_annotations
from g07.explain.cues import STUFF_LABELS

COUNTRIES = ["NO", "SE", "FI"]


def fake_model():
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(8), nn.Flatten(), nn.Linear(3 * 64, 16))
    model = GeoClassifier(nn.Linear(16, len(COUNTRIES)), encoder, COUNTRIES)
    return model.eval().requires_grad_(False)


def top_left_region():
    """The top-left ViT patch, pixels 0:14."""
    region = np.zeros((224, 224), dtype=bool)
    region[:14, :14] = True
    return region


def test_pixel_map_keeps_only_positive_evidence():
    patch_map = np.zeros((16, 16))
    patch_map[0, 0], patch_map[0, 1] = 2.0, -1.0
    pixels = pixel_map(patch_map)
    assert pixels.shape == (224, 224)
    assert (pixels[:14, :14] == 2).all() and (pixels[:14, 14:28] == 0).all()


def test_cue_share_and_enrichment():
    patch_map = np.zeros((16, 16))
    patch_map[0, 0] = 1.0
    rows = cue_shares(patch_map, {"sign": top_left_region(), "sky": ~top_left_region()})
    sign, sky = rows
    assert sign["share"] == pytest.approx(1) and sky["share"] == pytest.approx(0)
    assert sign["area"] == pytest.approx(196 / 224**2)
    assert sign["enrichment"] == pytest.approx(224**2 / 196)


def test_cue_share_of_an_empty_map_is_nan():
    rows = cue_shares(np.zeros((16, 16)), {"sign": top_left_region()})
    assert np.isnan(rows[0]["share"])


def test_cue_deletion_rows():
    torch.manual_seed(1)
    image = torch.rand(3, 224, 224)
    regions = {"sign": top_left_region(), "sky": ~top_left_region()}
    rows = cue_deletion(fake_model(), image, 0, regions, n_random=2)
    assert [r["label"] for r in rows] == ["sign", "sky"]
    assert all(np.isfinite([r["drop"], r["drop_random"], r["effect"]]).all() for r in rows)
    assert rows[0]["effect"] == pytest.approx(rows[0]["drop"] - rows[0]["drop_random"])
    assert cue_deletion(fake_model(), image, 0, {}) == []


def test_pointing_and_agreement():
    patch_map = np.zeros((16, 16))
    patch_map[0, 0] = 1.0
    assert pointing_hit(patch_map, top_left_region())
    assert not pointing_hit(patch_map, ~top_left_region())
    result = agreement(patch_map, top_left_region())
    assert result["hit"] and result["share"] == pytest.approx(1)


def test_summarize_cues_splits_correct_and_wrong():
    table = pd.DataFrame(
        {
            "method": ["ig"] * 4,
            "label": ["sign", "sign", "sky", "sky"],
            "correct": [True, False, True, False],
            "enrichment": [2.0, 4.0, 0.5, 1.5],
        }
    )
    summary = summarize_cues(table, "enrichment")
    assert summary.loc[("ig", "sign"), "mean"] == 3.0
    assert summary.loc[("ig", "sign"), "mean_correct"] == 2.0
    assert summary.loc[("ig", "sky"), "mean_wrong"] == 1.5


def test_annotations_roundtrip_and_regions(tmp_path):
    path = tmp_path / "annotations.csv"
    assert load_annotations(path).empty
    add_annotation(
        {"id": "1", "label": "sign", "x0": 0, "y0": 0, "x1": 28, "y1": 28, "source": "manual"},
        path,
    )
    add_annotation(
        {"id": "2", "label": "sky", "x0": "", "y0": "", "x1": "", "y1": "", "source": ""}, path
    )
    add_annotation(
        {"id": "3", "label": "none", "x0": "", "y0": "", "x1": "", "y1": "", "source": ""}, path
    )
    table = load_annotations(path)
    assert table.id.tolist() == ["1", "2", "3"]
    with pytest.raises(ValueError):
        add_annotation({"id": "4", "label": "cat"}, path)

    stuff = np.full((224, 224), -1, dtype=np.int8)
    stuff[:50] = STUFF_LABELS.index("sky")
    # 448 x 448 original -> the crop is the image at half size
    sign = human_region(table.iloc[0], stuff, 448, 448)
    assert sign.sum() == 14 * 14 and sign[:14, :14].all()
    assert human_region(table.iloc[1], stuff, 448, 448).sum() == 50 * 224
    assert human_region(table.iloc[2], stuff, 448, 448) is None
