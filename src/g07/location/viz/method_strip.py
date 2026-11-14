"""The method strip for the poster: how one photo becomes a prediction.

One wide figure, drawn at the real size of the poster (460 x 140 mm on an A0 poster), with the
text, the formulas and the colours of the poster in it:

    Image      the photo and the 512 numbers of the frozen encoder
    Training   one train photo: random start x0, shortest path to the true place x1, a point xt
               on it, the target arrow ut and the arrow of the network. The loss compares them.
    Network    the trained network v(x, t | c), learned on the left, used on the right
    Inference  the same globe four times, t = 0 ... 1: random points move along the arrows of
               the network and end up in the places that fit the photo

The strip needs only the sampling paths of one image (see `showcase_map.sampling_paths`), the
photo, its embedding and its true place, so it does not depend on the model class:

    paths = showcase_map.sampling_paths(net, showcase.embeddings[1:2], n=200, steps=16)[0]
    fig = method_strip.plot_method_strip(
        paths, showcase.photos[1], showcase.embeddings[1], showcase.latlon[1],
        save=RUN / "method_strip",
    )

Everything is laid out in millimetres of the 460 x 140 mm strip. `width_mm` scales the whole
strip (text, lines and dots too) for a poster of another size.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

from g07.location import sphere
from g07.location.viz import globe, style

# --- look: the colours and the font of the poster ---------------------------------------------
GREEN_DARK = "#1f4d3a"  # header, network
GREEN_MID = "#2e6b4f"  # title
GREEN_LIGHT = "#e6f3eb"  # boxes
ORANGE = "#c25a24"  # accent of the poster
TEXT = "#2b2b2b"
GREY = "#8a8a8a"
IMAGE_COLOR = style.PALETTE[1]  # the colour of this image on the map above
FONT = ["Calibri", "Carlito"]  # the poster uses Calibri, Carlito looks the same (else the default)
MATH = "cm"  # the classic formula font

# --- layout, in mm of the base strip ------------------------------------------------------------
W_MM, H_MM = 460.0, 140.0
PANELS = {  # x, width
    "image": (0.0, 64.0),
    "training": (78.0, 100.0),
    "network": (192.0, 52.0),
    "inference": (258.0, 202.0),
}
TITLE_SIZE, SUB_SIZE, CAPTION, FORMULA = 26, 19, 18, 22  # pt at the base size
LINE = 3.0  # factor for the thin lines of globe.py (coast, grid, rim), made for a small figure
CENTRE = (12.0, -88.0)  # the globe looks at the Americas
N_POINTS = 200
TRAIN_START, TRAIN_END, TRAIN_T, TRAIN_ERROR_DEG = (52.0, -128.0), (4.5, -74.5), 0.40, 32.0
TRAIN_ARROW_DEG = 24.0  # length of the target arrow and of the arrow of the network
ARROW_DEG = 24.0  # length of the small arrows on the inference globes
SHOW = (0.0, 0.3, 0.7, 1.0)  # the times of the four inference globes
MM_PT = 72.0 / 25.4


def _font_family() -> list[str]:
    """The first font of FONT that is installed, else the default font."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in FONT if name in installed][:1] or ["DejaVu Sans"]


def crop_to(image, aspect: float = 4 / 3) -> np.ndarray:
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


def medoid(latlon: np.ndarray) -> np.ndarray:
    """The point of the cloud with the smallest sum of distances to all others, (2,)."""
    latlon = np.asarray(latlon, dtype=np.float64)
    dist = sphere.haversine_km(latlon[:, None], latlon[None])
    return latlon[int(np.argmin(dist.sum(axis=1)))]


def _mix(a: str, b: str, t: float) -> tuple[float, float, float]:
    """Colour at the fraction t from a to b."""
    ra, rb = np.array(to_rgb(a)), np.array(to_rgb(b))
    return tuple((1 - t) * ra + t * rb)


class _Strip:
    """The figure while it is built: one axes in mm for text and arrows, one per globe."""

    def __init__(self, width_mm: float):
        self.scale = width_mm / W_MM
        self.fig = plt.figure(figsize=(width_mm / 25.4, H_MM * self.scale / 25.4))
        self.fig.patch.set_alpha(0.0)
        self.back = self._mm_axes(0, 0, W_MM, H_MM, zorder=0)
        self.top = self._mm_axes(0, 0, W_MM, H_MM, zorder=10)
        self.texts: list[tuple[plt.Text, tuple[float, float, float, float]]] = []

    def _mm_axes(self, x, y, w, h, zorder=1):
        ax = self.fig.add_axes([x / W_MM, y / H_MM, w / W_MM, h / H_MM], zorder=zorder)
        ax.set_xlim(x, x + w)
        ax.set_ylim(y, y + h)
        ax.axis("off")
        ax.patch.set_alpha(0.0)
        return ax

    def axes_mm(self, x, y, w, h):
        """A square-free axes at a place given in mm, with its own 0..1 coordinates."""
        ax = self.fig.add_axes([x / W_MM, y / H_MM, w / W_MM, h / H_MM], zorder=2)
        ax.patch.set_alpha(0.0)
        return ax

    # --- panels, text, arrows ---
    def panel(self, name: str, color: str = GREEN_LIGHT):
        x, w = PANELS[name]
        self.back.add_patch(
            FancyBboxPatch(
                (x, 0), w, H_MM, boxstyle="round,pad=0,rounding_size=4", fc=color, ec="none"
            )
        )

    def text(self, panel, x, y, s, size, *, weight="normal", color=TEXT, ha="left", va="baseline"):
        t = self.top.text(
            x,
            y,
            s,
            fontsize=size * self.scale,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            linespacing=1.18,
        )
        px, pw = PANELS[panel]
        self.texts.append((t, (px, 0.0, px + pw, H_MM)))
        return t

    def arrow(self, x0, y0, x1, y1, *, color=GREEN_DARK, dashed=False, lw=3.0, head=26.0):
        self.top.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": lw * self.scale,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": head * self.scale,
                "linestyle": (0, (2.2, 1.6)) if dashed else "-",
            },
        )

    # --- globes ---
    def globe(self, x, y, d):
        ax = self.axes_mm(x, y, d, d)
        globe.globe_axes(ax, CENTRE)
        for patch in ax.patches:
            patch.set_linewidth(patch.get_linewidth() * LINE * self.scale)
        for line in ax.lines:
            line.set_linewidth(line.get_linewidth() * LINE * self.scale)
        return ax

    def globe_line(self, ax, latlon, *, color, lw, dotted=False, alpha=1.0, zorder=3):
        xy, visible = globe.project(latlon, CENTRE)
        xy = np.where(visible[:, None], xy, np.nan)
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=color,
            lw=lw * self.scale,
            alpha=alpha,
            zorder=zorder,
            linestyle=(0, (1.0, 2.2)) if dotted else "-",
            solid_capstyle="round",
            dash_capstyle="round",
        )

    def globe_dots(
        self,
        ax,
        latlon,
        *,
        diameter_mm,
        face,
        edge="white",
        lw=1.2,
        alpha=1.0,
        zorder=4,
        marker="o",
    ):
        xy, visible = globe.project(np.atleast_2d(latlon), CENTRE)
        s = (diameter_mm * MM_PT * self.scale) ** 2
        ax.scatter(
            xy[visible, 0],
            xy[visible, 1],
            s=s,
            facecolors=face,
            edgecolors=edge,
            linewidths=lw * self.scale,
            alpha=alpha,
            zorder=zorder,
            marker=marker,
        )

    def globe_arrow(self, ax, start, end, *, color, lw=3.2, head=1.0, zorder=5):
        xy, visible = globe.project(np.array([start, end]), CENTRE)
        if visible.all():
            ax.annotate(
                "",
                xy=xy[1],
                xytext=xy[0],
                zorder=zorder,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": lw * self.scale,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 24 * head * self.scale,
                },
            )

    def globe_label(self, ax, latlon, s, offset, *, size=22, color=TEXT, ha="left", va="bottom"):
        xy, visible = globe.project(np.atleast_2d(latlon), CENTRE)
        if visible[0]:
            label = ax.annotate(
                s,
                xy=xy[0],
                xytext=(offset[0] * self.scale, offset[1] * self.scale),
                textcoords="offset points",
                fontsize=size * self.scale,
                color=color,
                ha=ha,
                va=va,
                zorder=8,
            )
            label.set_path_effects(
                [path_effects.withStroke(linewidth=5.0 * self.scale, foreground="white")]
            )


def _central(points, candidates, n, spacing=0.22):
    """Up to n of the candidates that lie well inside the visible disc and are not close together."""
    xy, visible = globe.project(points[candidates], CENTRE)
    inside = visible & (np.linalg.norm(xy, axis=-1) < 0.82)
    chosen: list[int] = []
    for i in np.flatnonzero(inside):
        if all(np.linalg.norm(xy[i] - xy[j]) > spacing for j in chosen):
            chosen.append(i)
        if len(chosen) == n:
            break
    return candidates[chosen]


def _tangent_step(point, direction_to, degrees):
    """End of an arrow of `degrees` that starts at `point` and points towards `direction_to`."""
    v = sphere.log_map(point, direction_to)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    unit = v / np.maximum(length, 1e-12)
    return sphere.exp_map(point, unit * np.radians(degrees))


def _rotated_end(point, direction_to, degrees, error_deg):
    """Like _tangent_step, but the arrow is turned by error_deg around the point."""
    mu = sphere.latlon_to_xyz(point)
    v = sphere.log_map(point, direction_to)
    unit = v / np.linalg.norm(v)
    a = np.radians(error_deg)
    turned = np.cos(a) * unit + np.sin(a) * np.cross(mu, unit)
    return sphere.exp_map(point, turned * np.radians(degrees))


# --- the four panels ------------------------------------------------------------------------------
def _draw_image(strip: _Strip, photo, embedding, color):
    strip.panel("image")
    x0 = PANELS["image"][0]
    strip.text("image", x0 + 5, 129, "Image", TITLE_SIZE, weight="bold", color=GREEN_MID)

    frame = 1.6
    px, py, pw, ph = x0 + 4, 81, 56, 42
    strip.back.add_patch(
        Rectangle((px - frame, py - frame), pw + 2 * frame, ph + 2 * frame, fc=color, ec="none")
    )
    ax = strip.axes_mm(px, py, pw, ph)
    ax.imshow(crop_to(photo), aspect="auto")
    ax.axis("off")

    strip.arrow(px + pw / 2, 79.5, px + pw / 2, 71.5, head=18.0)
    strip.text("image", px + pw / 2 + 3.5, 74.0, "GeoCLIP", CAPTION - 1, color=GREEN_DARK)

    values = np.asarray(embedding, dtype=np.float64).reshape(16, 32)
    limit = np.percentile(np.abs(values), 98)
    cmap = LinearSegmentedColormap.from_list("embedding", [color, "#ffffff", GREEN_MID])
    ax = strip.axes_mm(px, 56, pw, 14)
    ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    ax.axis("off")

    strip.text(
        "image",
        x0 + 5,
        51,
        "The photo becomes\n512 numbers $c$,\nfrom a frozen\nGeoCLIP encoder.",
        CAPTION,
        va="top",
    )


def _draw_training(strip: _Strip):
    strip.panel("training")
    x0, w = PANELS["training"]
    strip.text("training", x0 + 5, 129, "Training", TITLE_SIZE, weight="bold", color=GREEN_MID)
    strip.text("training", x0 + 5 + 41, 129, "learn the arrows", SUB_SIZE, color=GREY)

    d = 78.0
    ax = strip.globe(x0 + (w - d) / 2, 49.0, d)
    start, end = np.array(TRAIN_START), np.array(TRAIN_END)
    path = sphere.geodesic(start, end, np.linspace(0, 1, 80))
    strip.globe_line(ax, path, color=GREY, lw=2.6, dotted=True, zorder=3)
    xt = sphere.geodesic(start, end, TRAIN_T)

    target_end = _tangent_step(xt, end, TRAIN_ARROW_DEG)
    guess_end = _rotated_end(xt, end, TRAIN_ARROW_DEG, TRAIN_ERROR_DEG)
    strip.globe_arrow(ax, xt, target_end, color="#111111", lw=3.4)
    strip.globe_arrow(ax, xt, guess_end, color=GREEN_DARK, lw=3.4)

    strip.globe_dots(ax, start, diameter_mm=4.4, face=GREY)
    strip.globe_dots(ax, end, diameter_mm=5.0, face="#111111")
    strip.globe_dots(ax, xt, diameter_mm=4.6, face="white", edge="#111111", lw=1.8)

    strip.globe_label(ax, start, "$x_0$", (-8, 4), ha="right")
    strip.globe_label(ax, end, "$x_1$", (9, -12), ha="left", va="top")
    strip.globe_label(ax, xt, "$x_t$", (-11, 0), ha="right", va="center")
    strip.globe_label(ax, target_end, "$u_t$", (-11, 0), color="#111111", ha="right", va="center")
    strip.globe_label(ax, guess_end, "$v_\\theta$", (6, 8), color=GREEN_DARK)

    strip.text(
        "training",
        x0 + 5,
        46,
        "A random start $x_0$, the shortest\npath to the true place $x_1$ and a\n"
        "point $x_t$ on it. The network must\npoint along the path.",
        CAPTION,
        va="top",
    )
    strip.text(
        "training",
        x0 + w / 2,
        8.0,
        r"$\mathcal{L}=\Vert\, v_\theta(x_t,t\mid c)-u_t\,\Vert^{2}$",
        FORMULA,
        ha="center",
        va="center",
    )


def _draw_network(strip: _Strip):
    strip.panel("network", GREEN_DARK)
    x0, w = PANELS["network"]
    cx = x0 + w / 2
    strip.text("network", x0 + 5, 129, "Network", TITLE_SIZE, weight="bold", color="white")
    strip.text("network", cx, 103, r"$v_\theta$", 54, color="white", ha="center", va="center")
    strip.text("network", cx, 87, r"$(x,\,t\mid c)$", 23, color="white", ha="center", va="center")
    strip.text(
        "network",
        cx,
        77,
        "In: $x$, $t$, $c$\nOut: an arrow $v$",
        CAPTION - 1,
        color="white",
        ha="center",
        va="top",
    )
    strip.top.plot([x0 + 6, x0 + w - 6], [52, 52], color="white", lw=1.4 * strip.scale, alpha=0.7)
    strip.text(
        "network",
        cx,
        46,
        "81M weights\ntrained once\non 4M photos\nthen fixed",
        CAPTION - 1,
        color="white",
        ha="center",
        va="top",
    )


def _draw_inference(strip: _Strip, paths, color, truth, guess, number):
    strip.panel("inference")
    x0, w = PANELS["inference"]
    strip.text("inference", x0 + 5, 129, "Inference", TITLE_SIZE, weight="bold", color=GREEN_MID)
    strip.text(
        "inference", x0 + 5 + 47, 129, "from random points to an answer", SUB_SIZE, color=GREY
    )

    steps = paths.shape[1] - 1
    cell_w, cell_h = (w - 8) / 2, 55.5
    captions = (
        "Random places\non the Earth",
        "Each point takes\na step along its\ngreen arrow",
        "The arrows lead\nto places that\nfit the photo",
        "The answer: many\npoints, X = best\nguess, disc = truth",
    )
    rng = np.random.default_rng(0)
    trail_ids = rng.permutation(len(paths))[: min(80, len(paths))]

    for i, (t, caption) in enumerate(zip(SHOW, captions, strict=True)):
        col, row = i % 2, i // 2
        cx = x0 + 4 + col * cell_w
        cy = 15.0 + (1 - row) * cell_h
        k = round(t * steps)
        d = 44.0
        ax = strip.globe(cx + 1, cy + (cell_h - d) / 2, d)

        point_color = GREY if t == 0 else color
        if 0 < k < steps:
            for j in trail_ids:
                strip.globe_line(
                    ax, paths[j, : k + 1], color=point_color, lw=1.8, alpha=0.55, zorder=3
                )
        strip.globe_dots(
            ax,
            paths[:, k],
            diameter_mm=1.9,
            face=point_color,
            edge="white",
            lw=0.5,
            alpha=0.95,
            zorder=4,
        )
        if 0 < k < steps:
            for j in _central(paths[:, k], trail_ids, 9):
                tip = _tangent_step(paths[j, k], paths[j, k + 1], ARROW_DEG)
                strip.globe_arrow(ax, paths[j, k], tip, color=GREEN_DARK, lw=2.2, head=0.55)
        if k == steps:
            strip.globe_dots(
                ax,
                guess,
                diameter_mm=4.4,
                face="#111111",
                edge="white",
                lw=1.4,
                zorder=7,
                marker="X",
            )
            strip.globe_dots(ax, truth, diameter_mm=3.6, face=color, edge="white", lw=1.6, zorder=6)
            xy, visible = globe.project(np.atleast_2d(truth), CENTRE)
            if visible[0]:
                dx, dy = -0.30, 0.26  # the badge sits next to the place, like on the map
                ax.plot(
                    [xy[0, 0], xy[0, 0] + dx],
                    [xy[0, 1], xy[0, 1] + dy],
                    color="white",
                    lw=1.8 * strip.scale,
                    zorder=6,
                    solid_capstyle="round",
                )
                ax.scatter(
                    [xy[0, 0] + dx],
                    [xy[0, 1] + dy],
                    s=(6.2 * MM_PT * strip.scale) ** 2,
                    facecolors=color,
                    edgecolors="white",
                    linewidths=1.6 * strip.scale,
                    zorder=8,
                )
                ax.text(
                    xy[0, 0] + dx,
                    xy[0, 1] + dy,
                    str(number),
                    color="white",
                    fontsize=15 * strip.scale,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=9,
                )

        tx = cx + 1 + d + 3
        label = f"$t={t:g}$"
        strip.text("inference", tx, cy + cell_h - 9, label, 25, color=GREEN_DARK)
        strip.text("inference", tx, cy + cell_h - 15, caption, CAPTION, va="top")

    bar_x, bar_w = x0 + 4, w - 8
    strip.back.add_patch(
        FancyBboxPatch(
            (bar_x, 3), bar_w, 9.5, boxstyle="round,pad=0,rounding_size=2.5", fc="white", ec="none"
        )
    )
    strip.text(
        "inference",
        x0 + w / 2,
        7.8,
        r"$x\leftarrow\exp_x\!\left(\Delta t\cdot v_\theta(x,t\mid c)\right)$,  "
        r"16 steps with $\Delta t=1/16$",
        FORMULA - 1,
        ha="center",
        va="center",
    )


def _gap(left: str, right: str) -> tuple[float, float]:
    """The x range between two panels, in mm."""
    return PANELS[left][0] + PANELS[left][1], PANELS[right][0]


def plot_method_strip(
    paths: np.ndarray,
    photo,
    embedding: np.ndarray,
    truth,
    *,
    guess=None,
    number: int = 2,
    color: str = IMAGE_COLOR,
    n_points: int = N_POINTS,
    width_mm: float = W_MM,
    save: str | Path | None = None,
) -> Figure:
    """The method strip for one image.

    paths      sampling paths (n, steps + 1, 2) of (lat, lon), from random start to the answer
    photo      the image (h, w, 3)
    embedding  its 512 numbers
    truth      (lat, lon) of the true place
    guess      (lat, lon) of the best guess, default: the medoid of the final points
    number     the number of the image on the map above
    color      the colour of the image on the map above
    n_points   how many of the paths are drawn
    width_mm   width of the strip, 460 for an A0 poster, text and lines scale with it
    save       path without suffix (or with): writes a .png (300 dpi, transparent) and a .pdf
    """
    paths = np.asarray(paths, dtype=np.float64)[:n_points]
    if paths.ndim != 3 or paths.shape[-1] != 2 or paths.shape[1] < 4:
        raise ValueError("paths must have the shape (n, steps + 1, 2)")
    truth = np.asarray(truth, dtype=np.float64)
    guess = medoid(paths[:, -1]) if guess is None else np.asarray(guess, dtype=np.float64)

    with plt.rc_context(
        {
            "font.family": _font_family(),
            "mathtext.fontset": MATH,
            "mathtext.default": "it",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        strip = _Strip(width_mm)
        _draw_image(strip, photo, embedding, color)
        _draw_training(strip)
        _draw_network(strip)
        _draw_inference(strip, paths, color, truth, guess, number)

        left, right = _gap("image", "training")
        strip.arrow(left + 1.5, 72, right - 1.5, 72)
        strip.top.text(
            (left + right) / 2, 76, "$c$", fontsize=22 * strip.scale, ha="center", color=GREEN_DARK
        )
        left, right = _gap("training", "network")
        strip.arrow(left + 1.5, 72, right - 1.5, 72, dashed=True)
        strip.top.text(
            (left + right) / 2,
            76,
            "learn",
            fontsize=16 * strip.scale,
            ha="center",
            color=GREEN_DARK,
        )
        left, right = _gap("network", "inference")
        strip.arrow(left + 1.5, 72, right - 1.5, 72)
        strip.top.text(
            (left + right) / 2, 76, "use", fontsize=16 * strip.scale, ha="center", color=GREEN_DARK
        )

        strip.fig.canvas.draw()
        strip.fig.strip_texts = strip.texts
        if save is not None:
            base = Path(save).with_suffix("")
            strip.fig.savefig(base.with_suffix(".png"), dpi=300, transparent=True)
            strip.fig.savefig(base.with_suffix(".pdf"), transparent=True)
    return strip.fig