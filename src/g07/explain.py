"""Explainability: attribution maps, deletion/insertion faithfulness and the explainability subset.

Step-by-step versions: notebooks/04_explain.ipynb (B1), 05_explain_subset.ipynb (A3),
06_attribution.ipynb (A4).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch import nn
from torchvision.transforms.v2 import functional as TF

import g07.constants as C
import g07.interfaces as I
from g07.models.baselines import MLP
from g07.plotting import BLUES, OTHER, SERIES
from g07.utils import get_device

HEAD_PATH = C.OUTPUT_DIR / "baselines" / "country_mlp.pt"
EXPLAIN_IDS_PATH = C.OUTPUT_DIR / "explain" / "explain_ids.csv"

# np.trapz was renamed to np.trapezoid in NumPy 2.0
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# 1. Full model


class GeoClassifier(nn.Module):
    """Frozen encoder + country head: pixels in [0, 1] (B, 3, 224, 224) -> logits (B, C)."""

    def __init__(self, header, encoder, countries):
        super().__init__()
        self.header = header
        self.encoder = encoder
        self.countries = countries

    def forward(self, x):
        emb = self.encoder(x)
        logits = self.header(emb)
        return logits


def get_country_predictor_head(path=HEAD_PATH):
    """
    Input:
        path: checkpoint written by scripts/run_baselines.py
    Output:
        head: frozen MLP, embeddings (B, 512) -> logits (B, C)
        countries: country code of each logit index
    """
    ckpt = torch.load(path, map_location="cpu")
    head = MLP(ckpt["input_dim"], len(ckpt["countries"]))
    head.load_state_dict(ckpt["state_dict"])
    head.eval().requires_grad_(False)
    return head, ckpt["countries"]


def load_classifier(head_path=HEAD_PATH, device=None):
    """Frozen GeoCLIP encoder + country head as one GeoClassifier, in eval mode."""
    from g07.data.encoder import load_geo_encoder  # heavy import, only when the model is needed

    device = device or get_device()
    head, countries = get_country_predictor_head(head_path)
    return GeoClassifier(head, load_geo_encoder(device), countries).to(device).eval()


# 2. Saliency


def saliency(model, images, targets=None, method="grad"):
    """
    Input:
        model: pixels (B, 3, H, W) -> logits (B, C)
        images: (B, 3, H, W) in [0, 1]
        targets: class index per image; default is the predicted class
        method: "grad" (max |d logit / dx| over RGB) or "grad_x_input" (|d logit / dx * x|)
    Output:
        heatmaps: raw maps (B, H, W) as a NumPy array, normalize only for plotting
        targets: (B,) class indices that were explained
    """
    device = next(model.parameters()).device
    images = images.to(device).clone().requires_grad_(True)
    logits = model(images)

    if targets is None:
        targets = logits.argmax(dim=1)
    targets = torch.as_tensor(targets, device=device)

    # each logit depends only on its own image, so one backward pass gives every gradient
    scores = logits[torch.arange(len(images)), targets].sum()
    (grads,) = torch.autograd.grad(scores, images)

    if method == "grad":
        grads = grads.abs().amax(dim=1)
    elif method == "grad_x_input":
        grads = (grads * images).abs().amax(dim=1)
    else:
        raise ValueError(f"unknown method {method!r}")

    return grads.detach().cpu().numpy(), targets.cpu()


def smoothgrad(model, images, targets=None, n=16, sigma=0.15, seed=C.SEED):
    """
    Input:
        images: (B, 3, H, W) in [0, 1]
        targets: class per image; default is the predicted class of the clean image
        n: number of noisy copies; sigma: noise std in pixel units
    Output:
        heatmaps: (B, H, W) mean saliency over the n noisy copies, NumPy
        targets: (B,) class indices that were explained
    """
    device = next(model.parameters()).device
    images = images.to(device)
    b, c, h, w = images.shape

    # fix the explained class on the clean images; every noisy copy explains this class
    if targets is None:
        with torch.no_grad():
            targets = model(images).argmax(dim=1)

    # seeded noise on the model's device: same seed -> same maps
    g = torch.Generator(device=device).manual_seed(seed)
    smooth_heatmap = np.zeros((b, h, w), dtype=np.float32)
    for _ in range(n):
        noise = torch.randn(images.shape, generator=g, device=device) * sigma
        heat, t = saliency(model, (images + noise).clamp(0, 1), targets=targets)
        smooth_heatmap += heat / n

    return smooth_heatmap, t


def get_patches(heatmap, patch=14):
    """Pixel maps (B, H, W) -> patch maps (B, H/patch, W/patch), mean over each ViT patch."""
    heatmap = torch.as_tensor(heatmap, dtype=torch.float32)
    # (B, H, W) -> (B, 1, H, W): explicit channel axis for avg_pool2d
    scores = nn.functional.avg_pool2d(heatmap[:, None], patch)
    return scores[:, 0].numpy()


def attribute(model, images, targets=None, method="grad", **kwargs):
    """
    Input:
        method: "grad", "grad_x_input" or "smoothgrad"
        kwargs: method options, e.g. n and sigma for smoothgrad
    Output:
        maps: patch maps (B, 16, 16) as a NumPy array
        targets: (B,) class indices that were explained
    """
    if method in ("grad", "grad_x_input"):
        heatmap, targets = saliency(model, images, targets=targets, method=method)
    elif method == "smoothgrad":
        heatmap, targets = smoothgrad(model, images, targets=targets, **kwargs)
    else:
        raise ValueError(f"unknown method {method!r}")
    return get_patches(heatmap), targets


def attribute_loader(model, loader, method="grad", **kwargs):
    """attribute over a DataLoader, one batch at a time. Returns maps, images, targets."""
    images, maps, targets = [], [], []
    for batch in loader:
        images.append(batch[0])
        m, t = attribute(model, batch[0], method=method, **kwargs)
        maps.append(m)
        targets.append(t)
    return np.concatenate(maps), torch.cat(images), torch.cat(targets)


# 3. Deletion / insertion


def baseline_images(image):
    """Black image (deletion) and heavily blurred image (insertion) for one (3, H, W) image."""
    black = torch.zeros_like(image)
    blurred = TF.gaussian_blur(image, kernel_size=[31, 31], sigma=[10.0, 10.0])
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
    """Softmax probability of class `target` for every image in (N, 3, H, W), in chunks."""
    device = next(model.parameters()).device
    probs = []
    with torch.inference_mode():
        for batch in images.split(chunk):
            logits = model(batch.to(device))
            probs.append(nn.functional.softmax(logits, dim=1)[:, int(target)])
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


# 4. Figures (matplotlib Figure objects, no pyplot: works headless and in tests)


def plot_gradients(image, heatmap, ax, title=None):
    """Heatmap over the image. Scaled by its 99th percentile; alpha = importance."""
    heatmap = np.clip(heatmap / max(np.quantile(heatmap, 0.99), 1e-12), 0, 1)
    ax.imshow(image.permute(1, 2, 0).cpu().detach().numpy())
    ax.imshow(heatmap, cmap=BLUES, alpha=heatmap, vmin=0, vmax=1)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)


def plot_curves(result, rand, ax_del, ax_ins):
    """Deletion and insertion curves of the heatmap (blue) against random orderings (grey)."""
    panels = [
        (ax_del, "deletion_probs", "auc_del", "removed", "Deletion (lower AUC = better)"),
        (ax_ins, "insertion_probs", "auc_ins", "inserted", "Insertion (higher AUC = better)"),
    ]
    for ax, key, auc, verb, title in panels:
        ax.plot(rand["fractions"], rand[key], color=OTHER, label=f"random (AUC {rand[auc]:.3f})")
        ax.plot(
            result["fractions"],
            result[key],
            color=SERIES[0],
            label=f"saliency (AUC {result[auc]:.3f})",
        )
        ax.set(title=title, xlabel=f"fraction of patches {verb}", ylabel="p(target)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
        ax.legend()


# 5. Pipeline


def run_pipeline(
    model,
    images,
    image_ids: Sequence[str],
    out_dir: Path,
    split="test",
    method="grad",
    n_random=3,
    step=8,
    detect: Callable | None = None,
    originals: Sequence | None = None,
    true_countries: Sequence[str] | None = None,
):
    """
    Input:
        model: GeoClassifier or any module with .countries, pixels -> logits
        images: (B, 3, 224, 224) in [0, 1]
        image_ids: one id per image
        out_dir: everything is written here
        split: split name for the J1 result rows
        detect: optional cue detector, (original PIL image, image_id) -> J1 ImageBoxes
        originals: original PIL images, needed when detect is given
        true_countries: optional, only used in figure titles
    Output:
        table: one row per image with prediction and the four AUCs.
        Files: figures/<id>.png (heatmap + curves), auc.csv, results.json (J1 ResultRows),
        and with detect: boxes.json (J1 ImageBoxes) and figures/<id>_cues.png.
    """
    if detect is not None and (originals is None or len(originals) != len(images)):
        raise ValueError("detect needs one original image per input image")
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    heatmaps, targets = saliency(model, images, method=method)
    # patch maps for the curves, pixel maps for the overlay figure
    patch_maps = get_patches(heatmaps)

    rows = []
    for i, image_id in enumerate(image_ids):
        result = deletion_insertion(model, images[i], patch_maps[i], targets[i], step=step)
        rand = random_baseline(model, images[i], targets[i], n_seeds=n_random, step=step)

        pred = model.countries[int(targets[i])]
        title = f"pred {pred}" + (f" | true {true_countries[i]}" if true_countries else "")
        fig = Figure(figsize=(15, 4.2))
        axes = fig.subplots(1, 3)
        plot_gradients(images[i], heatmaps[i], axes[0], title=title)
        plot_curves(result, rand, axes[1], axes[2])
        fig.savefig(fig_dir / f"{image_id}.png")

        rows.append(
            {
                "id": str(image_id),
                "pred": pred,
                "true": true_countries[i] if true_countries else "",
                "auc_del": result["auc_del"],
                "auc_del_random": rand["auc_del"],
                "auc_ins": result["auc_ins"],
                "auc_ins_random": rand["auc_ins"],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "auc.csv", index=False)

    name = f"B_saliency_{method}"
    results = [
        I.ResultRow(name, split, f"{metric}_mean", table[metric].mean(), n=len(table))
        for metric in ("auc_del", "auc_del_random", "auc_ins", "auc_ins_random")
    ]
    I.write_results(results, out_dir / "results.json", run_info={"method": method, "step": step})

    if detect is not None:
        from g07.cues import draw_boxes  # only needed with a detector

        boxes = [detect(original, str(i)) for original, i in zip(originals, image_ids, strict=True)]
        I.save_boxes(boxes, out_dir / "boxes.json")
        for original, item in zip(originals, boxes, strict=True):
            fig = Figure(figsize=(6, 4.5))
            draw_boxes(original, item, fig.subplots())
            fig.savefig(fig_dir / f"{item.image_id}_cues.png")

    return table


# 6. Explainability subset (A3)


def test_predictions(model, emb_set, countries, device=None):
    """
    Input:
        model: country head, embeddings (N, 512) -> logits (N, C)
        emb_set: EmbeddingSet restricted to the test split
        countries: country code per logit index
    Output:
        DataFrame with id, country, pred, correct (one row per image)
    """
    device = device or get_device()
    # list -> array, so it can be indexed with an array of class indices
    countries = np.asarray(countries)
    model = model.to(device)
    emb = torch.as_tensor(emb_set.embeddings, device=device, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        logits = model(emb)
        pred_ids = logits.argmax(dim=1)
        pred_countries = countries[pred_ids.cpu().numpy()]

    true_countries = np.asarray(emb_set.country)
    return pd.DataFrame(
        {
            "id": emb_set.ids,
            "country": true_countries,
            "pred": pred_countries,
            "correct": pred_countries == true_countries,
        }
    )


def select_explain(df, countries, n=900, seed=C.SEED):
    """
    Input:
        df: output of test_predictions
        countries: class list of the head; rows with other countries are dropped
        n: subset size, half correct and half wrong (the larger group fills a short one)
        seed: sampling seed
    Output:
        DataFrame with up to n rows (same columns as df), sorted by id
    """
    # sort first so the sample depends only on the seed, not on row order
    df = df.sort_values("id").reset_index(drop=True)
    df = df[df.country.isin(countries)]

    correct, incorrect = df[df.correct], df[~df.correct]

    k_correct = min(n // 2, len(correct))
    k_incorrect = min(n - k_correct, len(incorrect))
    k_correct = min(n - k_incorrect, len(correct))

    sub = pd.concat(
        [
            correct.sample(k_correct, random_state=seed),
            incorrect.sample(k_incorrect, random_state=seed),
        ]
    )

    sub = sub.sort_values("id").reset_index(drop=True)
    return sub


def save_explain_ids(sub, path=EXPLAIN_IDS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)


def load_explain_ids(path=EXPLAIN_IDS_PATH):
    # ids are numeric strings; without dtype pandas reads them as int64
    return pd.read_csv(path, dtype={"id": str})
