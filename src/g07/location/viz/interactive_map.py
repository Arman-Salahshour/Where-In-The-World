"""Interactive world map for one prediction: where does the model think the image was taken?

The output is one self-contained HTML file (Leaflet through folium)
Open it in any browser, the background tiles are loaded from the internet.

What is drawn
    heat layer      the sampled location, so several modes show up
    green marker    the true location, if it is known


Demo: python -m g07.location.worldmap [output.html]
"""

from __future__ import annotations

import sys
from pathlib import Path

import folium
import numpy as np
from folium.plugins import HeatMap

from g07 import constants as C
from g07 import interfaces as I
from g07 import sphere


def best_guess(pred: I.Prediction) -> tuple[float, float]:
    """The point of the prediction, or the mean direction of its samples."""
    if pred.point is not None:
        return pred.point
    if pred.samples is not None:
        lat, lon = sphere.mean_direction(pred.samples)
        return float(lat), float(lon)
    raise ValueError("a map needs a point or samples, country probabilites alone are not enough")


def make_interactive_map(
    pred: I.Prediction, truth: tuple[float, float] | None = None, title: str | None = None
) -> folium.Map:
    lat, lon = best_guess(pred)
    m = folium.Map(location=[lat, lon], zoom_start=3, world_copy_jump=True, tiles="OpenStreetMap")

    if pred.samples is not None:
        HeatMap(pred.samples.tolist(), radius=18, blur=22, min_opacity=0.35).add_to(m)

    popup = f"best guess {lat:.2f}, {lon:.2f}"

    if pred.country_probs:
        top = sorted(pred.country_probs.items(), key=lambda kv: -kv[1])[:3]
        popup += "<br>" + "<br>".join(f"{c}: {p:.0%}" for c, p in top)
    folium.Marker([lat, lon], tooltip=popup, icon=folium.Icon(color="blue")).add_to(m)

    if truth is not None:
        err = float(sphere.haversine_km(np.array(truth), np.array([lat, lon])))
        folium.Marker(
            list(truth),
            tooltip=f"true location, {err:,.0f} km away",
            icon=folium.Icon(color="green"),
        ).add_to(m)

    if title:
        m.get_root().html.add_child(
            folium.Element(
                f'<div style="position:fixed;top:10px;left:60px;z-index:9999;background:white;'
                f'padding:4px 10px;border-radius:4px;font:14px sans-serif">{title}</div>'
            )
        )
    return m


def save_interactive_map(
    pred: I.Prediction,
    path: str | Path,
    truth: tuple[float, float] | None = None,
    title: str | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_interactive_map(pred, truth, title).save(str(path))
    return path


def demo_prediction(seed: int = 0) -> I.Prediction:
    """A two mode predicion (mostly Norway, partly Japan) -> shows more than one blob"""
    rng = np.random.default_rng(seed)
    mus = np.array([[59.9, 10.7], [35.7, 139.7]])
    samples = sphere.sample_vmf_mixture(
        np.array([0.7, 0.3]), mus, np.array([300.0, 300.0]), 300, rng
    )

    probs = {"NO": 0.55, "SE": 0.15, "JP": 0.3}
    return I.Prediction("demo", probs, (59.9, 10.7), samples)


def main(out_path: str | Path = C.OUTPUT_DIR / "examples" / "map.html") -> None:
    path = save_interactive_map(
        demo_prediction(), out_path, truth=(59.4, 10.4), title="demo prediction, not a real model"
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
