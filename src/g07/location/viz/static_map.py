"""Static world maps for the notebook and the report (PNG/PDF).

Building blocks, each draws one layer on world axes and works for any model:

    plot_points          dots where the images are
    plot_density         a density on a lat/lon grid, shaded like terrain (hillshade)
    plot_contours        labelled level lines of any field on a lat/lon grid
    plot_paths           sampling paths from noise to the answer, with arrows
    plot_markers         true location and best guess
    plot_hills           a density drawn as lit 3D hills

    world_grid           the lat/lon grid that the density and contour layers expect
    density_grid         density of a sample cloud on that grid (kernel smoothing of the samples)
    plot_prediction_map  all of the above for one prediction

A model only has to give a density array (from samples, or its exact density) and, if wanted, its
sampling paths.
"""

import contourpy
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb
from matplotlib.path import Path
from matplotlib.patches import Ellipse
from scipy import ndimage

from g07.location import sphere, vmf
from g07.location.viz import style

STEP_DEG = 1.0  # grid resolution of the density image
CHUNK = 200  # samples per block, keeps the (grid x samples) matrix small


def plot_points(
    ax: Axes,
    lat,
    lon,
    *,
    color: str = style.POINTS,
    label: str | None = None,
    size: float | np.ndarray = 4,
    alpha: float = 0.6,
    max_points: int = 50_000,
    seed: int = 0,
) -> Axes:
    """Dots at (lat, lon) in degrees. Draws at most max_points, a seeded random subset.

    size is one dot area for all points, or an array with one area per point.
    """
    style.world_axes(ax)
    lat, lon = np.asarray(lat), np.asarray(lon)
    if len(lat) > max_points:
        keep = np.random.default_rng(seed).choice(len(lat), max_points, replace=False)
        lat, lon = lat[keep], lon[keep]
        if np.ndim(size) > 0:
            size = np.asarray(size)[keep]
    ax.scatter(
        lon,
        lat,
        s=size,
        alpha=alpha,
        color=color,
        edgecolors="none",
        rasterized=True,
        label=label,
        zorder=1,
    )
    return style.world_axes(ax)


def world_grid(step: float = STEP_DEG):
    """Centres of a regular lat/lon grid over the globe, in degrees.

    Returns lats (n,), lons (m,) and the (lat, lon) of every cell as an array (n, m, 2).
    """
    lats = np.arange(-90 + step / 2, 90, step)
    lons = np.arange(-180 + step / 2, 180, step)
    cells = np.stack(np.meshgrid(lats, lons, indexing="ij"), axis=-1)
    return lats, lons, cells


def density_grid(samples, kappa_km: float = 300.0, step: float = STEP_DEG):
    """Smooth the samples with a von Mises-Fisher kernel and evaluate it on a lat/lon grid.

    This is only a smoother, it does not assume that the model is a vMF: any shape of the sample
    cloud stays. kappa_km is the width of the kernel in km (about one standard deviation).
    Returns lats, lons and the density per steradian with shape (len(lats), len(lons)).
    """
    kappa = vmf.kappa_from_km(kappa_km)
    lats, lons, cells = world_grid(step)
    grid = sphere.latlon_to_xyz(cells).reshape(-1, 3)
    points = sphere.latlon_to_xyz(samples)
    # vMF density kappa / (2 pi (1 - exp(-2 kappa))) * exp(kappa (cos - 1)), mean over samples
    norm = kappa / (2 * np.pi * (1 - np.exp(-2 * kappa)))
    total = np.zeros(len(grid))
    for start in range(0, len(points), CHUNK):
        cos = grid @ points[start : start + CHUNK].T
        total += np.exp(kappa * (cos - 1)).sum(axis=1)
    density = norm * total / len(points)
    return lats, lons, density.reshape(len(lats), len(lons))


def plot_density(
    ax: Axes,
    lats,
    lons,
    density,
    *,
    color: str = style.DENSITY,
    relief: bool = True,
    gamma: float = 0.5,
    light_azimuth: float = 315.0,
    light_altitude: float = 40.0,
    relief_strength: float = 25.0,
) -> Axes:
    """A density on a regular lat/lon grid, transparent where it is low.

    relief=True lights the density like terrain, so peaks look like hills (3D impression).
    gamma < 1 lifts weak modes; relief_strength scales the height of the hills.
    """
    style.world_axes(ax)
    density = np.asarray(density, dtype=float)
    scaled = np.clip(density / density.max(), 0, 1) ** gamma
    cmap = style.density_cmap(color)
    if relief:
        light = LightSource(azdeg=light_azimuth, altdeg=light_altitude)
        step = float(lats[1] - lats[0])
        rgba = light.shade(
            scaled, cmap=cmap, blend_mode="soft", vert_exag=relief_strength * step, dx=1, dy=1
        )
    else:
        rgba = cmap(scaled)
    half_lat, half_lon = (lats[1] - lats[0]) / 2, (lons[1] - lons[0]) / 2
    ax.imshow(
        rgba,
        extent=(lons[0] - half_lon, lons[-1] + half_lon, lats[0] - half_lat, lats[-1] + half_lat),
        origin="lower",
        interpolation="bilinear",
        zorder=2,
    )
    return style.world_axes(ax)


def plot_hills(
    ax: Axes,
    lats,
    lons,
    density,
    *,
    color: str = style.DENSITY,
    lift: float = 6.0,
    lean: float = 0.03,
    gamma: float = 0.6,
    cutoff: float = 0.04,
    levels: int = 100,
    foot_alpha: float = 0.5,
    alpha: float = 0.95,
    curve: float = 1.0,
    foot_tint: float = 0.55,
    top_shade: float = 0.3,
    peak: float | None = None,
    decades: float | None = None,
    min_mass: float = 0.002
) -> Axes:
    """A density on a regular lat/lon grid drawn as hills, like Dufour et al.

    The hill is a stack of `levels` filled contours of the density. Each contour is shifted
    north by lift degrees times its height and away from the middle of the map by lean times its
    longitude, so the peaks stand out. The colour runs from a light tint of `color` at the foot
    (foot_tint: 0 is the colour itself, 1 is white) over `color` to a dark tone at the peak
    (top_shade: the share of the colour that is left at the peak). The layers are nearly opaque,
    so the gradient is the colour ramp itself, without muddy overlaps.

    Height: by default the density relative to its own maximum, to the power gamma. To compare
    several hills, pass the same `peak` (the highest density of all of them) and a number of
    `decades`: the height is then 1 at the peak and 0 that many powers of ten below it, so sharp
    densities become tall spikes and wide ones low hills that are still visible.
    """
    style.world_axes(ax)
    density = np.asarray(density, dtype=float)
    peak = np.max(density) if peak is None else peak
    if decades is None:
        height = np.clip(density / peak, 0, 1) ** gamma
    else:
        height = np.clip(1 + np.log10(np.maximum(density / peak, 1e-300)) / decades, 0, 1)
        if min_mass:
            weight = np.cos(np.radians(np.asarray(lats)))[:, None]  # a cell is smaller near the poles
            mass = density * weight
            labels, n = ndimage.label(height > cutoff)
            share = ndimage.sum(mass, labels, index=np.arange(1, n + 1)) / mass.sum()
            keep = np.isin(labels, 1 + np.flatnonzero(share >= min_mass))
            height = np.where(keep, height, 0.0)
    contours = contourpy.contour_generator(
        np.asarray(lons), np.asarray(lats), height, fill_type=contourpy.FillType.OuterCode
    )
    base = np.array(to_rgb(color))
    ramp = LinearSegmentedColormap.from_list(
        "hill", [foot_tint * (1 - base) + base, base, top_shade * base]
    )
    for i, level in enumerate(np.linspace(cutoff, 1.0, levels, endpoint=False)):
        shapes, codes = contours.filled(level, 1.0 + 1e-4)  # everything above this height
        paths = [
            Path(np.column_stack([xy[:, 0] * (1 + lean * level), xy[:, 1] + lift * level]), code)
            for xy, code in zip(shapes, codes, strict=True)
        ]
        if not paths:
            continue
        t = (level - cutoff) / (1 - cutoff)
        ax.add_collection(
            PathCollection(
                paths,
                facecolors=[ramp(t)],
                edgecolors="none",
                alpha=foot_alpha + (alpha - foot_alpha) * t**curve,
                zorder=2 + i * 1e-3,
            )
        )
    # the coast again on top, faint: where it lies on land it changes nothing, over a hill it shows
    ax.add_collection(
        LineCollection(style.land_rings(), colors=style.COAST, linewidths=0.5, alpha=0.4, zorder=3)
    )
    return style.world_axes(ax)

def plot_places(
    ax: Axes,
    places,
    colors,
    *,
    labels=None,
    size: tuple[float, float] = (3.6, 1.7),
    offset: tuple[float, float] = (-17, -15),
) -> Axes:
    """Flat coloured discs at places (lat, lon), lying on the map, one colour per place.

    size is the width and height of the disc in degrees (flat, so it looks like it lies on the
    table). labels adds a numbered badge in the same colour, offset in points from the disc and
    joined to it by a thin line, so it never covers the density.
    """
    style.world_axes(ax)
    for k, ((lat, lon), color) in enumerate(zip(places, colors, strict=True)):
        ax.add_patch(
            Ellipse((lon, lat), *size, facecolor=color, edgecolor="white", linewidth=1.5, zorder=5)
        )
        if labels is not None:
            ax.annotate(
                labels[k],
                (lon, lat),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                color="white",
                bbox={"boxstyle": "circle,pad=0.25", "fc": color, "ec": "white", "lw": 1.2},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 1.2, "shrinkA": 0, "shrinkB": 0},
                zorder=6,
            )
    return style.world_axes(ax)

def plot_contours(
    ax: Axes,
    lats,
    lons,
    values,
    levels,
    *,
    color: str = style.CONTOUR,
    linewidth: float = 0.6,
    fmt: str = "%d",
    fontsize: float = 8,
) -> Axes:
    """Labelled level lines of a field on a regular lat/lon grid, e.g. the GeoScore around a point.

    values has the shape (len(lats), len(lons)). Each line connects the places with one level.
    """
    style.world_axes(ax)
    lines = ax.contour(
        lons, lats, np.asarray(values), levels=levels, colors=color, linewidths=linewidth, zorder=3
    )
    ax.clabel(lines, fmt=fmt, fontsize=fontsize)
    return style.world_axes(ax)


def _split_at_dateline(path: np.ndarray) -> list[np.ndarray]:
    """Cut a path of (lat, lon) where it jumps across +-180 degrees, so no line crosses the map."""
    jumps = np.flatnonzero(np.abs(np.diff(path[:, 1])) > 180) + 1
    return np.split(path, jumps)


def plot_paths(
    ax: Axes,
    paths,
    *,
    color: str = style.DENSITY,
    linewidth: float = 0.9,
    alpha: float = 0.55,
    arrows_at: tuple[float, ...] = (0.3, 0.65),
) -> Axes:
    """Sampling paths as thin lines with arrow heads that show the direction of the flow.

    paths: array (n_paths, n_steps, 2) of (lat, lon), from the noise (first step) to the answer.
    arrows_at: positions along the path, as fractions, where an arrow head is drawn.
    """
    style.world_axes(ax)
    paths = np.asarray(paths)
    segments = [
        piece[:, ::-1] for path in paths for piece in _split_at_dateline(path) if len(piece) > 1
    ]
    ax.add_collection(
        LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha, zorder=3)
    )
    n_steps = paths.shape[1]
    for path in paths:
        for fraction in arrows_at:
            i = min(int(fraction * (n_steps - 1)), n_steps - 2)
            start, end = path[i], path[i + 1]
            if abs(end[1] - start[1]) > 180:  # this step crosses the dateline, skip the arrow
                continue
            ax.annotate(
                "",
                xy=(end[1], end[0]),
                xytext=(start[1], start[0]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "alpha": alpha,
                    "lw": linewidth,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=3,
            )
    return style.world_axes(ax)


def plot_markers(ax: Axes, true_latlon=None, guess=None) -> Axes:
    """Green X at the true location and black X at the best guess (each optional)."""
    if guess is not None:
        ax.scatter(
            guess[1],
            guess[0],
            s=90,
            marker="x",
            linewidths=2.5,
            color=style.GUESS,
            zorder=4,
            label="best guess",
        )
    if true_latlon is not None:
        ax.scatter(
            true_latlon[1],
            true_latlon[0],
            s=110,
            marker="x",
            linewidths=3,
            color=style.TRUTH,
            zorder=5,
            label="true location",
        )
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))  # several calls must not repeat entries
    ax.legend(unique.values(), unique.keys(), loc="lower left", frameon=False)
    return style.world_axes(ax)


def plot_prediction_map(
    ax: Axes,
    prediction,
    true_latlon=None,
    background=None,
    kappa_km: float = 300.0,
    color: str = style.DENSITY,
    relief: bool = True,
    paths=None,
) -> Axes:
    """Where does the model think the image was taken? Every layer is optional.

    prediction    interfaces.Prediction: its samples give the density, its point (or the mean
                  direction of the samples) the best guess
    true_latlon   (lat, lon) of the true location, or None
    background    array (n, 2) of (lat, lon), e.g. all training locations, drawn in gray
    color         hue of the density and the paths, one per model or sample
    paths         array (n_paths, n_steps, 2) of sampling paths, or None
    """
    if prediction.samples is None and prediction.point is None:
        raise ValueError("a map needs a point or samples")
    style.world_axes(ax)
    if background is not None and len(background):
        background = np.asarray(background)
        plot_points(
            ax, background[:, 0], background[:, 1], color=style.BACKGROUND, size=2, alpha=0.35
        )
    if prediction.samples is not None:
        lats, lons, density = density_grid(np.asarray(prediction.samples), kappa_km)
        plot_density(ax, lats, lons, density, color=color, relief=relief)
    if paths is not None:
        plot_paths(ax, paths, color=color)
    guess = prediction.point
    if guess is None:
        guess = sphere.mean_direction(np.asarray(prediction.samples))
    return plot_markers(ax, true_latlon, guess)
