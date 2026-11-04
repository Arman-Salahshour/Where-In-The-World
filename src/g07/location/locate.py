"""Image in, world map out.

image file -> embedder -> predictor -> Prediction -> map.html

Every stage is replacable.
Today the embedder is a placeholder and the prediction is a random dummy,
so the map shows mape up locations. Later:
    embedder    the frozen GeoCLIP image encoder
    predictor   the shared heads, the vMF mixture and flow matching of comp A

Useage: python -m g07.location.locate path/to/image.jpg [output.hmtl]
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from g07 import constants as C
from g07 import interfaces as I
from g07.contract_demo import DummyPredictor
from g07.data import encoder
from g07.data.embeddings import load_embedding_set
from g07.location import worldmap
from g07.location.knn import KnnPredictor

Embedder = Callable[[Path], np.ndarray]


class HashEmbedder:
    """Placeholder: a fixed vector derived from the file bytes (same file, same vector)."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def __call__(self, image_path: Path) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(Path(image_path).read_bytes()).digest()[:8], "little")
        return np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)


class GeoClipEmbedder:
    """The frozen GeoCLIP embedder, same preprocessing as for the stored embeddings."""

    def __init__(self, encoder=None):
        from g07.data.encoder import load_geo_encoder

        self.encoder = encoder or load_geo_encoder()

    def __call__(self, image_path: Path) -> np.ndarray:
        return encoder.embed_image(self.encoder, image_path)


def locate(
    image_path: str | Path,
    out_html: str | Path = C.OUTPUT_DIR / "map.html",
    embed: Embedder | None = None,
    predictor: I.Predictor | None = None,
    truth: tuple[float, float] | None = None,
) -> I.Prediction:
    """Embed the image, predict, write the map and return the prediction."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    embed = embed or HashEmbedder()
    predictor = predictor or DummyPredictor()

    embedding = embed(image_path)[None, :]
    pred = predictor.predict(embedding, [image_path.name])[0]
    worldmap.save_map(pred, out_html, truth=truth, title=f"{image_path.name} ({predictor.name})")
    return pred


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Image in, world map out.")
    parser.add_argument("image")
    parser.add_argument("out_html", nargs="?", default=str(C.OUTPUT_DIR / "map.html"))
    parser.add_argument("--truth", help="true location as LAT,LON, adds a green marker")
    parser.add_argument("--dummy", action="store_true", help="fake embedder and predictor")
    parser.add_argument("--n-train", type=int, default=500_000, help="train images of the kNN")
    args = parser.parse_args(argv)

    truth = tuple(float(v) for v in args.truth.split(",")) if args.truth else None
    if args.dummy:
        embed, predictor = None, None
    else:
        train = load_embedding_set(args.n_train, n_val=0, n_test=0)  # train images only
        embed, predictor = GeoClipEmbedder(), KnnPredictor(train)
    pred = locate(args.image, args.out_html, embed, predictor, truth)
    lat, lon = worldmap.best_guess(pred)
    print(f"best guess {lat:.2f}, {lon:.2f}, map written to {args.out_html}")


if __name__ == "__main__":
    main()
