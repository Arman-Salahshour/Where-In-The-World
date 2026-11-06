"""Figures (matplotlib axes or Figure objects, no pyplot: works headless and in tests)."""

from __future__ import annotations

import numpy as np

from g07.plotting import BLUES, OTHER, SERIES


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


def plot_signed(image, patch_map, ax, title=None):
    """Signed (16, 16) map (ig, shapley) over the grey image: red supports the class, blue
    argues against it. Symmetric colour range."""
    vmax = max(float(np.abs(patch_map).max()), 1e-12)
    size = image.shape[-1]
    ax.imshow(image.mean(dim=0).detach().cpu().numpy(), cmap="gray")
    ax.imshow(
        patch_map,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        alpha=0.6,
        extent=(0, size, size, 0),
        interpolation="nearest",
    )
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)


def plot_mean_curves(
    curves, fractions, ax_del, ax_ins, ylabel="p(target) / p(target | full image)"
):
    """Mean normalised deletion and insertion curves per method (evaluate_maps output)."""
    for i, (method, c) in enumerate(curves.items()):
        color = OTHER if method == "random" else SERIES[i % len(SERIES)]
        ax_del.plot(fractions, c["deletion"].mean(axis=0), color=color, label=method)
        ax_ins.plot(fractions, c["insertion"].mean(axis=0), color=color, label=method)
    ax_del.set(title="Deletion (lower = better)", xlabel="fraction of patches removed")
    ax_ins.set(title="Insertion (higher = better)", xlabel="fraction of patches inserted")
    for ax in (ax_del, ax_ins):
        ax.set(ylabel=ylabel, xlim=(0, 1))
        ax.legend()
