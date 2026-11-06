"""Faithfulness: deletion/insertion curves (B1) and the evaluation over the subset (A5).

Deletion removes the most important patches first (black), insertion adds them first to a
blurred image. A faithful map makes p(target) drop fast (low deletion AUC) and rise fast
(high insertion AUC), compared with a random patch ordering.

p(target) is model.measure: the class probability (GeoClassifier) or the log density of the
target location (GeoLocator). Curves relative to the full image use model.relative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.v2 import functional as TF
from tqdm import tqdm

import g07.constants as C

# np.trapz was renamed to np.trapezoid in NumPy 2.0
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def baseline_images(images):
    """Black (deletion) and heavily blurred (insertion, IG, Shapley) versions of (3, H, W) or
    (B, 3, H, W) images."""
    black = torch.zeros_like(images)
    blurred = TF.gaussian_blur(images, kernel_size=[31, 31], sigma=[10.0, 10.0])
    return black, blurred


def patch_ranking(maps, grid=16):
    """Rank of every patch of one (16, 16) map, 0 = most important. Patches row by row."""
    maps = torch.as_tensor(maps, dtype=torch.float32)
    # pixel maps must go through get_patches first
    if maps.shape != (grid, grid):
        raise ValueError(f"expected a patch map ({grid}, {grid}), got {tuple(maps.shape)}")

    order = torch.argsort(maps.flatten(), descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order))
    return rank


def step_mask(rank, step=8, patch=14, size=224):
    """
    Input:
        rank: patch ranks from patch_ranking
        step: patches added to the mask per step
    Output:
        masks: (S, 1, size, size) bool, step s covers the ks[s] highest-ranked patches
        fractions: (S,) share of patches covered per step, from 0 to 1
    """
    g = size // patch
    n = g * g

    ks = torch.arange(0, n + 1, step=step, device=rank.device)
    if n % step != 0:
        ks = torch.cat([ks, torch.tensor([n], device=ks.device)], dim=0)

    masks = rank[None, :] < ks[:, None]
    masks = masks.view(-1, 1, g, g)
    masks = masks.repeat_interleave(patch, dim=-2).repeat_interleave(patch, dim=-1)
    return masks, ks.float() / n


def target_probs(model, images, target, chunk=32):
    """model.measure of `target` for every image in (N, 3, H, W), in chunks: the class
    probability, or the log density of the target location for the flow."""
    device = next(model.parameters()).device
    probs = []
    # no_grad, not inference_mode: the flow's divergence needs forward-mode autodiff
    with torch.no_grad():
        for batch in images.split(chunk):
            probs.append(model.measure(batch.to(device), target).float())
    return torch.cat(probs).cpu().numpy()


def deletion_insertion(model, image, heatmap, target, step=8, patch=14):
    """
    Input:
        image: one image (3, H, W) in [0, 1]
        heatmap: its patch map (16, 16), e.g. from get_patches
        target: the class the heatmap explains
    Output:
        dict with fractions, deletion_probs, insertion_probs, auc_del, auc_ins.
        Deletion removes the top patches first (lower AUC = better heatmap),
        insertion adds them first to a blurred image (higher AUC = better).
    """
    black, blurred = baseline_images(image)
    rank = patch_ranking(heatmap, grid=image.shape[-1] // patch)
    masks, fractions = step_mask(rank, step=step, patch=patch, size=image.shape[-1])
    masks = masks.to(image.device)

    x_del = torch.where(masks, black, image)
    x_ins = torch.where(masks, image, blurred)

    deletion_probs = target_probs(model, x_del, target)
    insertion_probs = target_probs(model, x_ins, target)
    fractions = fractions.cpu().numpy()

    return {
        "fractions": fractions,
        "deletion_probs": deletion_probs,
        "insertion_probs": insertion_probs,
        "auc_del": float(_trapezoid(deletion_probs, fractions)),
        "auc_ins": float(_trapezoid(insertion_probs, fractions)),
    }


def random_baseline(model, image, target, n_seeds=3, seed=C.SEED, patch=14, **kwargs):
    """deletion_insertion for random patch orderings, averaged over n_seeds."""
    rng = np.random.default_rng(seed)
    # random patch maps directly: same orderings as random pixel maps, no pooling needed
    g = image.shape[-1] // patch
    runs = [
        deletion_insertion(
            model, image, rng.random((g, g), dtype=np.float32), target, patch=patch, **kwargs
        )
        for _ in range(n_seeds)
    ]
    return {
        "fractions": runs[0]["fractions"],
        "deletion_probs": np.mean([r["deletion_probs"] for r in runs], axis=0),
        "insertion_probs": np.mean([r["insertion_probs"] for r in runs], axis=0),
        "auc_del": float(np.mean([r["auc_del"] for r in runs])),
        "auc_ins": float(np.mean([r["auc_ins"] for r in runs])),
    }


# A5: every method on every subset image

FAITHFULNESS_DIR = C.OUTPUT_DIR / "explain" / "faithfulness"


def save_maps(path, ids, maps, targets):
    """Patch maps of one method, with the image ids and explained classes they belong to."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.asarray(ids, dtype=str), maps=maps, targets=np.asarray(targets))


def load_maps(path, ids):
    """Saved patch maps for exactly these ids (same order), or None if missing or stale."""
    if not path.exists():
        return None
    with np.load(path) as f:
        if f["ids"].tolist() != list(ids):
            return None
        return f["maps"]


def save_targets(path, ids, first, second, correct):
    """Explained target per image (first), the target of the sanity check (second) and whether
    the prediction is correct. Targets are classes (country head) or unit vectors (flow)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=np.asarray(ids, dtype=str),
        first=np.asarray(first),
        second=np.asarray(second),
        correct=np.asarray(correct, dtype=bool),
    )


def load_targets(path):
    """ids, first and second target as tensors, correct; see save_targets."""
    with np.load(path) as f:
        first, second = torch.as_tensor(f["first"]), torch.as_tensor(f["second"])
        return f["ids"].tolist(), first, second, f["correct"]


def evaluate_maps(model, images, maps, targets, step=8, n_random=3):
    """
    Input:
        images: (N, 3, H, W) in [0, 1]
        maps: {method: (N, 16, 16) patch maps}, all explaining `targets`
        targets: (N,) explained class per image
    Output:
        table: one row per image and method ("random" included) with index, method, p_full,
            auc_del, auc_ins, del_norm, ins_norm: AUCs of the curves relative to the full image
            (classifier: p / p_full, 1 = the full-image level; flow: log p - log p_full, 0)
        curves: {method: {"deletion": (N, S), "insertion": (N, S)}}, normalised like the AUCs
        fractions: (S,) x-axis of the curves
    """
    methods = [*maps, "random"]
    rows = []
    curves = {m: {"deletion": [], "insertion": []} for m in methods}

    for i in tqdm(range(len(images)), desc="deletion/insertion"):
        target = targets[i]
        results = {m: deletion_insertion(model, images[i], maps[m][i], target, step) for m in maps}
        results["random"] = random_baseline(model, images[i], target, n_seeds=n_random, step=step)

        # the first deletion step is the untouched image
        p_full = float(results["random"]["deletion_probs"][0])
        fractions = results["random"]["fractions"]
        for m in methods:
            r = results[m]
            deletion = model.relative(r["deletion_probs"], p_full)
            insertion = model.relative(r["insertion_probs"], p_full)
            rows.append(
                {
                    "index": i,
                    "method": m,
                    "p_full": p_full,
                    "auc_del": r["auc_del"],
                    "auc_ins": r["auc_ins"],
                    "del_norm": float(_trapezoid(deletion, fractions)),
                    "ins_norm": float(_trapezoid(insertion, fractions)),
                }
            )
            curves[m]["deletion"].append(deletion)
            curves[m]["insertion"].append(insertion)

    curves = {m: {k: np.stack(v) for k, v in c.items()} for m, c in curves.items()}
    return pd.DataFrame(rows), curves, results["random"]["fractions"]


def bootstrap_ci(values, n_boot=1000, seed=C.SEED):
    """Mean and 95% percentile bootstrap interval of the mean."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def summarize(table, metrics=("del_norm", "ins_norm")):
    """
    Input:
        table: evaluate_maps table with a boolean `correct` column
    Output:
        one row per group (all, correct, wrong), method and metric: mean and 95% bootstrap CI.
        "<metric>_vs_random" is the paired per-image difference method - random.
    """
    rows = []
    groups = {"all": table, "correct": table[table.correct], "wrong": table[~table.correct]}
    for group, df in groups.items():
        if df.empty:
            continue
        for metric in metrics:
            # one column per method, one row per image: paired differences to random
            wide = df.pivot(index="index", columns="method", values=metric)
            for method in df.method.unique():
                mean, low, high = bootstrap_ci(wide[method])
                rows.append([group, method, metric, mean, low, high, len(wide)])
                if method != "random":
                    diff = wide[method] - wide["random"]
                    mean, low, high = bootstrap_ci(diff)
                    rows.append([group, method, f"{metric}_vs_random", mean, low, high, len(wide)])
    columns = ["group", "method", "metric", "mean", "ci_low", "ci_high", "n"]
    return pd.DataFrame(rows, columns=columns)
