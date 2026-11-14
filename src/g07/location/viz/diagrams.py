"""Drawings of the method for the notebook, the paper and the poster."""

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch

from g07.location.viz import style

PATH_COLOR = style.PALETTE[2]  # the point and its velocity
CONDITION_COLOR = style.PALETTE[1]  # the noise level and the image
INK = "#2b2b2b"


def _tint(color: str, amount: float = 0.14) -> tuple[float, float, float]:
    """The color mixed with white, for the fill of a box."""
    return tuple(1 - amount * (1 - c) for c in to_rgb(color))


def _box(ax, x, y, w, h, text, color=INK, fontsize=9.5, dashed=False, bold=False):
    """A rounded box with its centre at (x, y)."""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=0.18",
        facecolor=_tint(color, 0.16),
        edgecolor=color,
        linewidth=1.3,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        zorder=3,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def _arrow(ax, start, end, color=INK, rad=0.0, dashed=False):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 1.4,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 11,
            "linestyle": "--" if dashed else "-",
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=1,
    )


def _plus(ax, x, y, color=INK):
    ax.add_patch(Circle((x, y), 0.32, facecolor="white", edgecolor=color, linewidth=1.3, zorder=2))
    ax.text(x, y, "+", ha="center", va="center", fontsize=13, color=INK, zorder=3)


def _times(ax, x, y, color=INK):
    ax.add_patch(Circle((x, y), 0.32, facecolor="white", edgecolor=color, linewidth=1.3, zorder=2))
    ax.text(x, y - 0.02, "×", ha="center", va="center", fontsize=13, color=INK, zorder=3)


def _panel(ax, xlim, ylim, label):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(xlim[0], ylim[1], label, fontsize=11, fontweight="bold", va="top")


def network_diagram():
    """The network: the whole picture on top and one residual block below."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12.5, 7.6), gridspec_kw={"height_ratios": [1.0, 0.62], "hspace": 0.05}
    )

    # (a) the whole network
    _panel(top, (-0.2, 19.2), (-1.3, 6.6), "(a) The network")
    _box(top, 1.4, 4.8, 2.8, 1.1, "Point $x$\n3 numbers", PATH_COLOR)
    _box(top, 1.4, 2.9, 2.8, 1.1, r"Noise level $\kappa$" + "\n1 number", CONDITION_COLOR)
    _box(top, 1.4, 1.0, 2.8, 1.1, "Image embedding\n512 numbers", CONDITION_COLOR)

    _box(top, 4.9, 4.8, 2.4, 1.1, "Linear\n+ norm", PATH_COLOR)
    _box(top, 4.9, 2.9, 2.4, 1.1, "Sines, cosines\n+ small MLP", CONDITION_COLOR)
    _box(top, 4.9, 1.0, 2.4, 1.1, "Linear\nlayer", CONDITION_COLOR)
    _box(
        top,
        4.9,
        -0.65,
        3.5,
        0.9,
        "learned “no image”\nvector (10 % of training)",
        CONDITION_COLOR,
        fontsize=8,
        dashed=True,
    )
    for y in (4.8, 2.9, 1.0):
        _arrow(top, (2.8, y), (3.7, y), PATH_COLOR if y > 4 else CONDITION_COLOR)
    _arrow(top, (4.9, -0.2), (4.9, 0.45), CONDITION_COLOR, dashed=True)

    _plus(top, 7.5, 1.95, CONDITION_COLOR)
    _arrow(top, (6.1, 2.9), (7.35, 2.2), CONDITION_COLOR)
    _arrow(top, (6.1, 1.0), (7.35, 1.7), CONDITION_COLOR)
    _box(top, 9.6, 1.95, 2.5, 1.2, "Conditioning\nvector", CONDITION_COLOR, bold=True)
    _arrow(top, (7.82, 1.95), (8.35, 1.95), CONDITION_COLOR)

    _box(
        top,
        9.6,
        4.8,
        4.0,
        1.5,
        "12 residual blocks\nwith adaptive layer norm",
        PATH_COLOR,
        bold=True,
    )
    _arrow(top, (6.1, 4.8), (7.6, 4.8), PATH_COLOR)
    _arrow(top, (9.6, 2.55), (9.6, 4.05), CONDITION_COLOR)

    _box(top, 14.2, 4.8, 2.6, 1.5, "Final adaptive\nnorm + linear", PATH_COLOR)
    _arrow(top, (11.6, 4.8), (12.9, 4.8), PATH_COLOR)
    top.plot([10.85, 14.2], [1.95, 1.95], color=CONDITION_COLOR, lw=1.4, zorder=1)
    _arrow(top, (14.2, 1.95), (14.2, 4.05), CONDITION_COLOR)

    _box(top, 17.7, 4.8, 2.8, 1.5, "Velocity $v$\n3 numbers", PATH_COLOR, bold=True)
    _arrow(top, (15.5, 4.8), (16.3, 4.8), PATH_COLOR)
    top.text(
        17.7,
        3.75,
        "projected onto the\ntangent plane",
        ha="center",
        va="top",
        fontsize=8.5,
        color=INK,
        linespacing=1.2,
    )

    # (b) one block
    _panel(bottom, (-0.2, 19.2), (-0.4, 4.4), "(b) One residual block")
    y = 2.3
    _box(bottom, 1.3, y, 1.8, 1.0, "$h$", PATH_COLOR)
    _box(bottom, 4.2, y, 2.4, 1.0, "Layer norm", PATH_COLOR)
    _times(bottom, 6.5, y)
    _plus(bottom, 7.9, y)
    _box(bottom, 11.0, y, 3.8, 1.0, "MLP: linear, GELU, linear", PATH_COLOR)
    _times(bottom, 13.9, y)
    _plus(bottom, 15.5, y)
    _box(bottom, 17.7, y, 2.0, 1.0, "$h$ (new)", PATH_COLOR)
    for a, b in [
        (2.2, 3.0),
        (5.4, 6.18),
        (6.82, 7.58),
        (8.22, 9.1),
        (12.9, 13.58),
        (14.22, 15.18),
        (15.82, 16.7),
    ]:
        _arrow(bottom, (a, y), (b, y), PATH_COLOR)
    # the skip connection around the block
    bottom.plot([1.3, 1.3], [y + 0.5, 3.7], color=PATH_COLOR, lw=1.4)
    bottom.plot([1.3, 15.5], [3.7, 3.7], color=PATH_COLOR, lw=1.4)
    _arrow(bottom, (15.5, 3.7), (15.5, y + 0.32), PATH_COLOR)
    bottom.text(
        8.4,
        3.85,
        "skip connection: the block only adds a correction",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=INK,
    )

    _box(bottom, 8.2, 0.2, 3.0, 0.9, "Conditioning vector", CONDITION_COLOR, bold=True)
    bottom.plot([8.2, 8.2], [0.65, 0.95], color=CONDITION_COLOR, lw=1.4)
    bottom.plot([6.5, 13.9], [0.95, 0.95], color=CONDITION_COLOR, lw=1.4)
    _arrow(bottom, (6.5, 0.95), (6.5, y - 0.32), CONDITION_COLOR)
    _arrow(bottom, (7.9, 0.95), (7.9, y - 0.32), CONDITION_COLOR)
    _arrow(bottom, (13.9, 0.95), (13.9, y - 0.32), CONDITION_COLOR)
    bottom.text(6.35, 1.5, "scale", ha="right", va="center", fontsize=8.5, color=INK)
    bottom.text(8.05, 1.5, "shift", ha="left", va="center", fontsize=8.5, color=INK)
    bottom.text(14.05, 1.5, "gate", ha="left", va="center", fontsize=8.5, color=INK)
    bottom.text(
        10.6,
        0.2,
        "each is computed by a linear layer that starts at 0,\n"
        "so every block starts as the identity",
        ha="left",
        va="center",
        fontsize=8.5,
        color=INK,
        linespacing=1.2,
    )
    return fig


if __name__ == "__main__":
    figure = network_diagram()
    figure.savefig("network_diagram.pdf", bbox_inches="tight")
    figure.savefig("network_diagram.png", dpi=170, bbox_inches="tight")