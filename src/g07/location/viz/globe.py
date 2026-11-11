"""Orthographic globes for the method figures: the Earth as seen from space.

    project            (lat, lon) to the flat position on the globe seen from a centre
    globe_axes         the globe: ocean, land, graticule and rim
    plot_globe_points  dots on the visible side
    plot_globe_path    a line along the surface, optionally with an arrow head
    plot_globe_arrow   an arrow that starts at a point and moves it along the surface

Everything takes (lat, lon) in degrees. Only the side that faces the viewer is drawn.
"""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Polygon

from g07.location import sphere
from g07.location.viz import style

OCEAN = "#e7eef6"
GRATICULE = "#b9c4d0"
RIM = "#3b3b3b"


def project(latlon, centre) -> tuple[np.ndarray, np.ndarray]:
    """Flat positions (..., 2) on the unit disc and a mask of the points on the visible side."""
    latlon = np.asarray(latlon, dtype=np.float64)
    lat, lon = np.radians(latlon[..., 0]), np.radians(latlon[..., 1])
    lat0, lon0 = np.radians(centre[0]), np.radians(centre[1])
    dlon = lon - lon0
    x = np.cos(lat) * np.sin(dlon)
    y = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dlon)
    depth = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(dlon)
    return np.stack([x, y], axis=-1), depth > 0


def _onto_rim(xy: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Move the points on the far side to the rim, so a land polygon is cut along the rim."""
    out = xy.copy()
    length = np.linalg.norm(out, axis=-1, keepdims=True)
    far = ~visible
    out[far] = out[far] / np.maximum(length[far], 1e-9)
    return out


def globe_axes(ax: Axes, centre, grid_step: float = 30.0, land: bool = True) -> Axes:
    """Draw the globe seen from the point centre = (lat, lon) on an axes."""
    ax.add_patch(Circle((0, 0), 1.0, facecolor=OCEAN, edgecolor="none", zorder=0))
    if land:
        for ring in style.land_rings():
            xy, visible = project(ring[:, ::-1], centre)
            if visible.any():
                ax.add_patch(
                    Polygon(
                        _onto_rim(xy, visible),
                        closed=True,
                        facecolor=style.LAND,
                        edgecolor=style.COAST,
                        linewidth=0.35,
                        zorder=1,
                    )
                )
    line = np.linspace(-90, 90, 181)
    for lon in np.arange(-180, 180, grid_step):
        _draw_line(ax, np.column_stack([line, np.full_like(line, lon)]), centre, GRATICULE, 0.5)
    around = np.linspace(-180, 180, 361)
    for lat in np.arange(-90 + grid_step, 90, grid_step):
        _draw_line(ax, np.column_stack([np.full_like(around, lat), around]), centre, GRATICULE, 0.5)
    ax.add_patch(Circle((0, 0), 1.0, facecolor="none", edgecolor=RIM, linewidth=0.9, zorder=6))
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def _draw_line(ax: Axes, latlon, centre, color: str, linewidth: float, zorder: float = 2):
    xy, visible = project(latlon, centre)
    xy = np.where(visible[:, None], xy, np.nan)  # a gap where the line goes behind the globe
    ax.plot(
        xy[:, 0], xy[:, 1], color=color, linewidth=linewidth, zorder=zorder, solid_capstyle="round"
    )


def plot_globe_points(
    ax: Axes, centre, latlon, color: str = style.POINTS, size: float = 6, alpha: float = 0.8
) -> Axes:
    xy, visible = project(latlon, centre)
    ax.scatter(
        xy[visible, 0], xy[visible, 1], s=size, color=color, alpha=alpha, linewidths=0, zorder=4
    )
    return ax


def plot_globe_path(
    ax: Axes, centre, latlon, color: str = style.DENSITY, linewidth: float = 1.6, arrow: bool = True
) -> Axes:
    """A path (n, 2) of (lat, lon). With arrow, a head at the middle shows the direction."""
    _draw_line(ax, latlon, centre, color, linewidth, zorder=3)
    if arrow:
        xy, visible = project(latlon, centre)
        i = len(xy) // 2
        if visible[i] and visible[i + 1]:
            _arrow(ax, xy[i], xy[i + 1], color, linewidth)
    return ax


def _arrow(ax: Axes, start, end, color: str, linewidth: float) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": linewidth,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 14,
        },
        zorder=5,
    )


def plot_globe_arrow(
    ax: Axes, centre, latlon, direction, length_deg: float = 14.0, color: str = "#1a1a1a"
) -> Axes:
    """An arrow from the point latlon along the tangent direction (3,), about length_deg long.

    direction is a vector in 3D that lies in the tangent plane of the sphere at the point.
    """
    start = sphere.latlon_to_xyz(np.asarray(latlon, dtype=np.float64))
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    angle = np.radians(length_deg)
    end = np.cos(angle) * start + np.sin(angle) * direction
    ends = sphere.xyz_to_latlon(np.stack([start, end]))
    xy, visible = project(ends, centre)
    if visible.all():
        _arrow(ax, xy[0], xy[1], color, 2.2)
    return ax