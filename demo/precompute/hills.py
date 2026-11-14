"""Density hills with a colour gradient from the foot to the peak.

The same drawing as `g07.location.viz.static_map.plot_hills` (a stack of filled contours, each
shifted north by its height, so the peaks stand up like in Dufour et al.), but the colour runs
through several colours of a palette instead of light -> colour -> dark of one colour. It draws
only the hills: no land and no coast, the app has its own map.

Every image gets one palette. The app picks the rounds of a game so that their palettes differ.
"""

from __future__ import annotations

import contourpy
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path
from scipy import ndimage

# Gradients from the foot (light, a bit transparent) to the peak (deep, not black, so the peak
# still shows on a dark background). They are bright enough for the dark blue game.
PALETTES = {
    "sunset": ["#ffe29a", "#ff9a5a", "#f2545b", "#a4245f"],
    "aurora": ["#c6ffdd", "#4fd1c5", "#2b8bd6", "#4b3fb6"],
    "flamingo": ["#ffd6ec", "#ff7eb6", "#d63c97", "#7a2a8c"],
    "citrus": ["#fbffb0", "#c8f169", "#4cc38a", "#137a7f"],
    "amber": ["#fff1c1", "#ffc24b", "#f5822a", "#b3401e"],
    "lagoon": ["#d4fbff", "#5ee0f0", "#1f9fd8", "#1f4fa8"],
    "orchid": ["#efe0ff", "#c39bff", "#8b5cf6", "#5121a8"],
}
PALETTE_NAMES = list(PALETTES)


def palette_for(index: int) -> str:
    """The palette of the index-th image of the pool, in turn."""
    return PALETTE_NAMES[index % len(PALETTE_NAMES)]


def plot_gradient_hills(
    ax: Axes,
    lats,
    lons,
    density,
    colors: list[str],
    *,
    peak: float | None = None,
    decades: float = 4.0,
    cutoff: float = 0.12,
    lift: float = 10.0,
    lean: float = 0.0,
    levels: int = 100,
    foot_alpha: float = 0.55,
    alpha: float = 0.97,
    min_mass: float = 0.002,
) -> None:
    """Hills of a density on a regular lat/lon grid, coloured from colors[0] (foot) to colors[-1].

    Height: 1 at `peak` (default: the density's own maximum) and 0 `decades` powers of ten below
    it. Hills that hold less than `min_mass` of the probability are left out (small specks).
    """
    density = np.asarray(density, dtype=float)
    peak = density.max() if peak is None else peak
    height = np.clip(1 + np.log10(np.maximum(density / peak, 1e-300)) / decades, 0, 1)
    if min_mass:
        weight = np.cos(np.radians(np.asarray(lats)))[:, None]  # cells are smaller near the poles
        mass = density * weight
        labels, n = ndimage.label(height > cutoff)
        share = ndimage.sum(mass, labels, index=np.arange(1, n + 1)) / mass.sum()
        height = np.where(np.isin(labels, 1 + np.flatnonzero(share >= min_mass)), height, 0.0)

    contours = contourpy.contour_generator(
        np.asarray(lons), np.asarray(lats), height, fill_type=contourpy.FillType.OuterCode
    )
    ramp = LinearSegmentedColormap.from_list("hill", colors)
    for i, level in enumerate(np.linspace(cutoff, 1.0, levels, endpoint=False)):
        shapes, codes = contours.filled(level, 1.0 + 1e-4)  # everything above this height
        paths = [
            Path(np.column_stack([xy[:, 0] * (1 + lean * level), xy[:, 1] + lift * level]), code)
            for xy, code in zip(shapes, codes, strict=True)
        ]
        if not paths:
            continue
        t = (level - cutoff) / (1 - cutoff)  # 0 at the foot, 1 at the peak
        ax.add_collection(
            PathCollection(
                paths,
                facecolors=[ramp(t)],
                edgecolors="none",
                alpha=foot_alpha + (alpha - foot_alpha) * t,
                zorder=2 + i * 1e-3,
            )
        )
