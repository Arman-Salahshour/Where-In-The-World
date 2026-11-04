"""Image in, world map out.

image file -> embedder -> predictor -> Prediction -> map.html

Embedder: the frozen GeoCLIP image encoder. Predictor: any model that returns a Prediction,
today the kNN, later the vMF mixture and the flow matching model of component A.

Usage: python -m g07.location.locate path/to/image.jpg [output.html]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

from g07 import constants as C
from g07 import interfaces as I
from g07.data import encoder
from g07.data.embeddings import load_embedding_set
from g07.location.knn import KnnPredictor
from g07.location.viz import interactive_map

Embedder = Callable[[Path], np.ndarray]


class GeoClipEmbedder:
    """The frozen GeoCLIP embedder, same preprocessing as for the stored embeddings."""

    def __init__(self, geo_encoder=None):
        self.geo_encoder = geo_encoder or encoder.load_geo_encoder()

    def __call__(self, image_path: Path) -> np.ndarray:
        return encoder.embed_image(self.geo_encoder, image_path)


def locate(
    image_path: str | Path,
    embed: Embedder,
    predictor: I.Predictor,
    out_html: str | Path = C.OUTPUT_DIR / "map.html",
    truth: tuple[float, float] | None = None,
) -> I.Prediction:
    """Embed the image, predict, write the map and return the prediction."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    embedding = embed(image_path)[None, :]
    pred = predictor.predict(embedding, [image_path.name])[0]
    interactive_map.save_interactive_map(
        pred, out_html, truth=truth, title=f"{image_path.name} ({predictor.name})"
    )
    return pred


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Image in, world map out.")
    parser.add_argument("image")
    parser.add_argument("out_html", nargs="?", default=str(C.OUTPUT_DIR / "map.html"))
    parser.add_argument("--truth", help="true location as LAT,LON, adds a green marker")
    parser.add_argument("--n-train", type=int, default=500_000, help="train images of the kNN")
    args = parser.parse_args(argv)

    truth = tuple(float(v) for v in args.truth.split(",")) if args.truth else None
    train = load_embedding_set(args.n_train, n_val=0, n_test=0)  # train images only
    pred = locate(args.image, GeoClipEmbedder(), KnnPredictor(train), args.out_html, truth)
    lat, lon = interactive_map.best_guess(pred)
    print(f"best guess {lat:.2f}, {lon:.2f}, map written to {args.out_html}")


if __name__ == "__main__":
    main()
