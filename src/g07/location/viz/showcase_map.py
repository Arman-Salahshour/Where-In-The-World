"""The showcase map: the same few images for every model, so models compare at a glance.

One world map with the density of a model for each showcase image as a coloured hill, the photos
placed around it in the same colours, and a flat disc with a number at every true place. It works
for every location model, because it only needs the shared `Prediction`:

    mixture   an exact density (vMF head, kNN)       hills from the density
    samples   a sample cloud (flow matching)         hills from the samples, smoothed with a small kernel
    point     only a best guess (coordinate regressor)  no hills, a black X at the guess
    nothing   (country classifier)                   photos and true places only

Typical use, for any model with a predictor:

    showcase = load_showcase()
    predictions = predictor.predict(showcase.embeddings, showcase.ids)
    fig = plot_showcase_map(predictions, showcase, save=RUN / "showcase_map")

Flow matching can also draw a few sampling paths, from the noise to the answer:

    paths = sampling_paths(net, showcase.embeddings)
    fig = plot_showcase_map(predictions, showcase, paths=paths)

The heights of the hills share one scale within a figure (log scale, `decades` powers of ten
below the sharpest density), so a sure image is a tall spike and an unsure one a low hill.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from g07.location import sphere, vmf
from g07.location.viz import static_map, style

# The images we always use to show results. Everything below belongs to them, in this order:
# 1 Iceland (sure and right), 2 Colombia (torn between places), 3 Ethiopia (wide density),
# 4 Norway (density along the coast).
SHOWCASE_IDS = ("489528185623429", "1157350064713592", "771599460194705", "813872259242986")
LIFTS = (10.0, 18.0, 20.0, 10.0)  # height of the 3D lift in degrees, the northern ones get less
PHOTO_POS = ((0.20, 0.69), (0.07, 0.14), (0.64, 0.08), (0.60, 0.67))  # lower left corner (x, y)

FIG_SIZE = (16.0, 6.7)
PHOTO_W = 0.16  # photo width as a fraction of the figure
ASPECT = 4 / 3  # every photo is cut to this width / height
Y_RANGE = (-58.0, 92.0)  # no Antarctica, room for the hills in the north
CHUNK = 50  # samples per block when smoothing, the 0.5 degree grid needs memory


@dataclass
class Showcase:
    """The showcase images: ids, embeddings, true places (lat, lon) and photos, in one order."""

    ids: list[str]
    embeddings: np.ndarray
    latlon: np.ndarray
    photos: list


def load_showcase() -> Showcase:
    """The showcase images from the test split."""
    import g07.constants as C
    from g07.data.embeddings import load_embedding_set
    from g07.data.osv5m import image_by_id

    test = load_embedding_set(1_000, n_val=C.N_EVAL, n_test=None).select("test")
    position = {str(i): k for k, i in enumerate(test.ids)}
    rows = [position[i] for i in SHOWCASE_IDS]
    return Showcase(
        ids=list(SHOWCASE_IDS),
        embeddings=test.embeddings[rows],
        latlon=np.column_stack([test.lat[rows], test.lon[rows]]),
        photos=[image_by_id(i, "test") for i in SHOWCASE_IDS],
    )


def crop_to(image, aspect: float = ASPECT) -> np.ndarray:
    """Centre crop of an image to a width / height ratio."""
    image = np.asarray(image)
    h, w = image.shape[:2]
    if w / h > aspect:
        new_w = int(h * aspect)
        left = (w - new_w) // 2
        return image[:, left : left + new_w]
    new_h = int(w / aspect)
    top = (h - new_h) // 2
    return image[top : top + new_h]


def density_on_grid(prediction, kappa_km: float = 40.0, step: float = 0.5):
    """(lats, lons, density) of a prediction on a world grid, or None if it has no density.

    An exact mixture is evaluated as it is. A sample cloud is smoothed with a vMF kernel of
    `kappa_km` (about one standard deviation in km), which keeps the shape of the cloud.
    """
    if prediction.mixture is not None:
        lats, lons, cells = static_map.world_grid(step)
        mixture = prediction.mixture
        log_p = vmf.vmf_mixture_logpdf(
            cells, np.asarray(mixture.weights), np.asarray(mixture.mus), np.asarray(mixture.kappas)
        )
        return lats, lons, np.exp(log_p)
    if prediction.samples is not None:
        static_map.CHUNK, old = CHUNK, static_map.CHUNK
        try:
            return static_map.density_grid(np.asarray(prediction.samples), kappa_km, step)
        finally:
            static_map.CHUNK = old
    return None


def sampling_paths(net, embeddings: np.ndarray, n: int = 8, steps: int = 16, seed: int = 0):
    """Sampling paths of a flow matching network, a list with an array (n, steps + 1, 2) per image."""
    import torch

    from g07.location.model import flow_matching

    device = next(net.parameters()).device
    torch.manual_seed(seed)
    paths = []
    for embedding in embeddings:
        batch = torch.as_tensor(np.asarray(embedding)[None], dtype=torch.float32, device=device)
        _, path = flow_matching.sample(net, batch, n=n, steps=steps, return_path=True)
        paths.append(sphere.xyz_to_latlon(path[0].cpu().numpy().astype(np.float64)))
    return paths


def plot_showcase_map(
    predictions,
    showcase: Showcase,
    *,
    paths=None,
    first_step: int = 4,
    kappa_km: float = 40.0,
    step: float = 0.5,
    decades: float = 4.0,
    cutoff: float = 0.12,
    show_guess: bool | None = None,
    title: str | None = None,
    save: str | Path | None = None,
) -> Figure:
    """The showcase map for one model.

    predictions  one Prediction per showcase image, in the order of showcase.ids
    paths        sampling paths per image (see sampling_paths), only the part from `first_step` on
                 is drawn, or None
    kappa_km     width of the smoothing kernel for models that give samples only
    decades      the hill has height 0 this many powers of ten below the sharpest density
    show_guess   draw the best guess as a black X. None: only for models without a density
    title        a short text in the upper left corner, e.g. the model name
    save         path without suffix (or with): writes a .png (300 dpi) and a .pdf
    """
    n = len(showcase.ids)
    if len(predictions) != n or n != len(LIFTS):
        raise ValueError(f"need {len(LIFTS)} predictions in the order of the showcase images")
    colors = style.PALETTE[:n]
    photo_h = PHOTO_W * FIG_SIZE[0] / ASPECT / FIG_SIZE[1]

    grids = [density_on_grid(p, kappa_km, step) for p in predictions]
    peaks = [grid[2].max() for grid in grids if grid is not None]
    peak = max(peaks) if peaks else None  # one height scale for all images

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    style.world_axes(ax)
    for k, (prediction, grid, color) in enumerate(zip(predictions, grids, colors, strict=True)):
        if paths is not None:
            static_map.plot_paths(
                ax, np.asarray(paths[k])[:, first_step:], color=color, linewidth=0.9, alpha=0.6,
                arrows_at=(0.3, 0.6),
            )
        if grid is not None:
            lats, lons, density = grid
            static_map.plot_hills(
                ax, lats, lons, density, color=color, peak=peak, decades=decades,
                cutoff=cutoff, lift=LIFTS[k],
            )
        if prediction.point is not None and (show_guess or (show_guess is None and grid is None)):
            static_map.plot_markers(ax, guess=prediction.point)

        photo = fig.add_axes([*PHOTO_POS[k], PHOTO_W, photo_h])
        photo.imshow(crop_to(showcase.photos[k]))
        photo.set_xticks([])
        photo.set_yticks([])
        for spine in photo.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(5)
        photo.text(
            0.05, 0.92, str(k + 1), transform=photo.transAxes, fontsize=13, weight="bold",
            color="white", va="top", bbox={"boxstyle": "circle", "fc": color, "ec": "none"},
        )

    static_map.plot_places(
        ax, [tuple(p) for p in showcase.latlon], colors, labels=[str(k + 1) for k in range(n)]
    )
    ax.set_ylim(*Y_RANGE)
    if title:
        ax.text(0.01, 0.98, title, transform=ax.transAxes, fontsize=16, weight="bold", va="top")

    if save is not None:
        base = Path(save).with_suffix("")
        fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    return fig