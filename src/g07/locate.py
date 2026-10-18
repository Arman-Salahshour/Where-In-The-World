"""Image in, word map out.

image file -> embedder -> predictor -> Prediction -> map.html

Every stage is replacable.
Today the embedder is a placeholder and the prediction is a random dummy,
so the map shows mape up locations. Later:
    embedder    the frozen GeoCLIP image encoder
    predictor   the shared heads, the vMF mixture and flow matching of comp A

Useage: python -m g07.locate path/to/image.jpg [output.hmtl]
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from g07 import constants as C
from g07 import interfaces as I
from g07 import worldmap
from g07.contract_demo import DummyPredictor

Embedder = Callable[[Path], np.ndarray]


class HashEmbedder:
    """Placeholder: a fixed vector derived from the file bytes (same file, same vector)."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def __call__(self, image_path: Path) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(Path(image_path).read_bytes()).digest()[:8], "little")
        return np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)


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


def main(image: str, out_html: str | Path = C.OUTPUT_DIR / "map.html") -> None:
    pred = locate(image, out_html)
    lat, lon = worldmap.best_guess(pred)
    print(f"best guess {lat:.2f}, {lon:.2f}, map written to {out_html}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m g07.locacte image [output.html] ")
    main(*sys.argv[1:3])
