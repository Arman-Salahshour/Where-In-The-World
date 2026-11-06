"""Look of the static maps: colors and the world background.

The land outlines are Natural Earth 1:110m (public domain, naturalearthdata.com), stored as a
small JSON file next to this module.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb

LAND = "#f4f4f2"
COAST = "#3b3b3b"
POINTS = "#4c78a8"  # image locations
BACKGROUND = "#9a9a9a"  # reference points behind a density
PALETTE = ["#5b3a9a", "#e07b39", "#3b7dbf", "#c0508b", "#6a9a3a"]  # one color per sample or model
DENSITY = PALETTE[1]
TRUTH = "#2e8b3d"
GUESS = "#1a1a1a"
CONTOUR = "#1a1a1a"  # level lines of a field

LAT_RANGE = (-58.0, 84.0)  # no images further south or north, and Antarctica is cut off
LAND_FILE = Path(__file__).parent / "data" / "land_110m.json"
_LAND_GID = "land"


@lru_cache(maxsize=1)
def land_rings() -> list[np.ndarray]:
    """Outer rings of all land polygons, each an array (n, 2) of (lon, lat) in degrees."""
    return [np.array(ring) for ring in json.loads(LAND_FILE.read_text())]


def palette(i: int) -> str:
    """The i-th color for a sample or a model, repeating after the end."""
    return PALETTE[i % len(PALETTE)]


def density_cmap(color: str = DENSITY) -> LinearSegmentedColormap:
    """From fully transparent to the solid color, so a density blends into the land below."""
    red, green, blue = to_rgb(color)
    return LinearSegmentedColormap.from_list(
        "density", [(red, green, blue, 0.0), (red, green, blue, 0.6), (red, green, blue, 1.0)]
    )


def world_axes(ax: Axes, region: tuple[float, float, float, float] | None = None) -> Axes:
    """Land with thin coast lines on plain longitude/latitude axes, no frame.

    region = (lon_min, lon_max, lat_min, lat_max) zooms in, default is the whole world.
    Only the first call on an axes sets the view, so later layers do not change it.
    """
    if not any(c.get_gid() == _LAND_GID for c in ax.collections):
        land = PolyCollection(
            land_rings(), facecolors=LAND, edgecolors=COAST, linewidths=0.5, zorder=0
        )
        land.set_gid(_LAND_GID)
        ax.add_collection(land)
        lon_min, lon_max, lat_min, lat_max = region or (-180, 180, *LAT_RANGE)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_autoscale_on(False)  # later layers must not move the view
    return ax
