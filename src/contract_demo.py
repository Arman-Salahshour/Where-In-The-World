"""Writes one tiny example of every contract file to output/examples/ and reads it back.

Run by `make`. It shows how a component produces and consumes the shared types, and it gives the
CI job something to upload. DummyPredictor is the smallest possible Predictor.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import interfaces as I


class DummyPredictor:
    """Random but valid predictions. Shows the Predictor interface, replace it with a real head."""

    name = "dummy"

    def __init__(self, countries: Sequence[str] = ("NO", "CA", "FR", "JP"), seed: int = 0):
        self.countries = list(countries)
        self.rng = np.random.default_rng(seed)

    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[I.Prediction]:
        preds = []
        for image_id in image_ids:
            p = self.rng.dirichlet(np.ones(len(self.countries)))
            lat, lon = self.rng.uniform(-60, 60), self.rng.uniform(-170, 170)
            samples = np.stack([self.rng.normal(lat, 2, 20), self.rng.normal(lon, 2, 20)], axis=1)
            samples = np.clip(samples, [-90, -180], [90, 180])
            probs = dict(zip(self.countries, p.tolist(), strict=True))
            preds.append(I.Prediction(image_id, probs, (lat, lon), samples))
        return preds


def main(out_dir: str = "output/examples") -> None:
    out = Path(out_dir)
    ex = I.examples()

    ex["embeddings"].save(out / "embeddings.npz")
    I.save_predictions(ex["predictions"], out / "predictions.json")
    I.save_boxes(ex["boxes"], out / "boxes.json")
    I.write_results(
        ex["rows"], out / "results.json", run_info={"note": "dummy example, not a real run"}
    )

    # Read everything back -> prove the round trip works.
    emb = I.EmbeddingSet.load(out / "embeddings.npz")
    preds = I.load_predictions(out / "predictions.json")
    boxes = I.load_boxes(out / "boxes.json")
    _, rows = I.read_results(out / "results.json")

    dummy = DummyPredictor().predict(emb.embeddings, emb.ids)
    assert len(dummy) == len(emb)
    print(
        f"wrote and re-read {len(emb)} embeddings, {len(preds)} predictions, "
        f"{len(boxes)} box sets, {len(rows)} result rows in {out}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:2])
