"""A7 and A8: which cues the attributions point at, and which cues the model really uses.

cue_shares      share of the positive attribution inside each cue region, per area
cue_deletion    p(target) drop when a cue region is removed, vs random regions of the
                same shape and area (for the flow: drop of log p of the target location)
agreement       A8: pointing game and share for the human cue of an image
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import g07.constants as C
from g07.explain.faithfulness import target_probs


def pixel_map(patch_map, size=224):
    """(16, 16) patch map -> (size, size) map of its positive part: the evidence for the class."""
    factor = size // patch_map.shape[-1]
    pixels = np.repeat(np.repeat(patch_map, factor, axis=0), factor, axis=1)
    return np.clip(pixels, 0, None)


def cue_shares(patch_map, regions):
    """
    Input:
        patch_map: (16, 16) attribution map of one image
        regions: {label: (224, 224) bool mask}, from cues.cue_regions
    Output:
        rows: label, area (fraction of the image), share (fraction of the positive attribution),
        enrichment = share / area (1 = no more than its size, > 1 = the map favours the cue)
    """
    pixels = pixel_map(patch_map)
    total = pixels.sum()
    rows = []
    for label, mask in regions.items():
        area = float(mask.mean())
        share = float(pixels[mask].sum() / total) if total > 0 else np.nan
        rows.append({"label": label, "area": area, "share": share, "enrichment": share / area})
    return rows


def cue_deletion(model, image, target, regions, n_random=3, seed=C.SEED):
    """
    Input:
        image: (3, 224, 224) in [0, 1]
        target: explained class
        regions: {label: (224, 224) bool mask}
        n_random: random placements of each region (same shape and area, shifted with wrap-around)
    Output:
        rows: label, area, drop (p_full - p with the cue black), drop_random (mean over the
        random placements), effect = drop - drop_random (> 0: the cue matters beyond its size)
    """
    rng = np.random.default_rng(seed)
    size = image.shape[-1]
    labels = list(regions)

    # one batch: the full image, then per cue the cue mask and its random placements
    masks = [np.zeros((size, size), dtype=bool)]
    for label in labels:
        masks.append(regions[label])
        for _ in range(n_random):
            shift = tuple(int(s) for s in rng.integers(0, size, size=2))
            masks.append(np.roll(regions[label], shift, axis=(0, 1)))
    masks = torch.as_tensor(np.stack(masks))[:, None]

    probs = target_probs(model, torch.where(masks, torch.zeros_like(image), image), target)
    p_full = probs[0]
    per_cue = probs[1:].reshape(len(labels), 1 + n_random)

    rows = []
    for label, p in zip(labels, per_cue, strict=True):
        drop, drop_random = p_full - p[0], p_full - p[1:].mean()
        rows.append(
            {
                "label": label,
                "area": float(regions[label].mean()),
                "drop": float(drop),
                "drop_random": float(drop_random),
                "effect": float(drop - drop_random),
            }
        )
    return rows


def pointing_hit(patch_map, region):
    """True if the centre of the highest-scoring patch lies inside the region."""
    factor = region.shape[0] // patch_map.shape[0]
    row, col = np.unravel_index(np.argmax(patch_map), patch_map.shape)
    return bool(region[row * factor + factor // 2, col * factor + factor // 2])


def agreement(patch_map, region):
    """A8: pointing hit, share and enrichment of the positive attribution in the human cue."""
    share = cue_shares(patch_map, {"human": region})[0]
    return {"hit": pointing_hit(patch_map, region), **share}


def summarize_cues(table, value, by=("method", "label")):
    """Mean of `value` per group, split by correct/wrong, plus how many images have the cue."""
    out = table.groupby([*by, "correct"])[value].agg(["mean", "count"]).unstack("correct")
    out.columns = [f"{stat}_{'correct' if ok else 'wrong'}" for stat, ok in out.columns]
    return pd.concat([table.groupby(list(by))[value].agg(["mean", "count"]), out], axis=1)
