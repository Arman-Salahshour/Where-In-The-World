"""World maps of location predictions: a heatmap from the prediction samples on lon/lat axes.

sample_density          vMF kernel density of K samples on a lat/lon grid
plot_prediction_map     heatmap + predicted point + true location on world axes
"""

import numpy as np

import g07.sphere as sphere
from g07.plotting import BLUES, INK, OTHER, SERIES, world_axes


def sample_density(samples, kappa_km=300.0, step=1.0):
    """
    Input:
        samples: (K, 2) predicted locations (lat, lon) in degrees
        kappa_km: spread of the kernel around each sample, in km
        step: grid resolution in degrees
    Output:
        lat: (n_lat,), lon: (n_lon,) grid axes in degrees (the map extent of world_axes)
        density: (n_lat, n_lon) mixture density per unit area of the sphere
    """
    samples = np.asarray(samples, dtype=np.float64)
    lat = np.arange(-60.0, 85.0 + step, step)
    lon = np.arange(-180.0, 180.0 + step, step)
    grid = np.stack(np.meshgrid(lat, lon, indexing="ij"), axis=-1)
    k = len(samples)
    kappa = sphere.kappa_from_km(kappa_km)
    logp = sphere.vmf_mixture_logpdf(grid, np.full(k, 1.0 / k), samples, np.full(k, kappa))
    return lat, lon, np.exp(logp)


def plot_prediction_map(ax, prediction, true_latlon=None, background=None, kappa_km=300.0):
    """
    Input:
        ax: matplotlib axes
        prediction: J1 Prediction; its samples become the heatmap, its point a cross
        true_latlon: optional (lat, lon) of the image, drawn as a star
        background: optional (N, 2) locations drawn as grey dots, e.g. all sample images
    """
    world_axes(ax)
    if background is not None and len(background):
        ax.scatter(
            background[:, 1],
            background[:, 0],
            s=4,
            color=OTHER,
            linewidths=0,
            label="sample images",
            zorder=1,
        )
    if prediction.samples is not None:
        lat, lon, density = sample_density(prediction.samples, kappa_km=kappa_km)
        density = density / density.max()
        ax.imshow(
            density,
            extent=(lon[0], lon[-1], lat[0], lat[-1]),
            origin="lower",
            cmap=BLUES,
            alpha=density,
            vmin=0,
            vmax=1,
            interpolation="bilinear",
            zorder=2,
        )
    if prediction.point is not None:
        ax.scatter(
            prediction.point[1],
            prediction.point[0],
            marker="X",
            s=90,
            color=SERIES[1],
            edgecolors="white",
            label="predicted point",
            zorder=4,
        )
    if true_latlon is not None:
        ax.scatter(
            true_latlon[1],
            true_latlon[0],
            marker="*",
            s=180,
            color=INK,
            edgecolors="white",
            label="true location",
            zorder=5,
        )
    ax.legend(loc="lower left")
