"""One fixed plot theme for the project. Call set_theme() once at the top of a notebook."""

import matplotlib as mpl
from cycler import cycler
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import g07.constants as C

# Categorical colors in a fixed order (colorblind-checked on adjacent pairs).
# In scatter plots use at most 3 of them, plus OTHER for the rest.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#c3c2b7"
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

# Sequential map (one hue, light -> dark) for magnitudes such as density
BLUES = LinearSegmentedColormap.from_list(
    "geo_blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


def set_theme():
    if "geo_blues" not in mpl.colormaps:
        mpl.colormaps.register(BLUES)
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "figure.dpi": 110,
            "figure.facecolor": SURFACE,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 200,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": OTHER,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=SERIES),
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.titlepad": 10,
            "axes.labelcolor": INK_2,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "lines.linewidth": 2,
            "patch.force_edgecolor": True,
            "patch.edgecolor": SURFACE,  # thin surface-colored gap between adjacent bars
            "patch.linewidth": 0.8,
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
            "image.cmap": "geo_blues",
        }
    )


def world_axes(ax):
    """Lon/lat axes with equal aspect, so maps are not stretched."""
    ax.set(xlim=(-180, 180), ylim=(-60, 85), xlabel="longitude", ylabel="latitude", aspect="equal")
    return ax


def savefig(fig, name):
    """Save to output/figures/<name>.png (for the report and poster). name may contain
    subfolders, e.g. "explain/A5_curves"; they are created."""
    path = C.FIGURES_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
