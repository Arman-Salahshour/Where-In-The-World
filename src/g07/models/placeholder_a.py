"""Placeholder for component A: a nearest neighbour predictor on stored embeddings.

It lets the evaluation, the map and the test run end to end before real models
(vMF mixture, flow matching) exist.
The k nearest training image vote: their locations are the samples,
their mean direction is the point and their countries give the probabilities.

Replace it with A by returning the same Prediction objects.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

import g07.interfaces as I
import g07.sphere as sphere


class KnnPlaceholder:
    name = "A_placeholder"

    def __init__(self, train: I.EmbeddingSet, k: int = 20):
        if len(train) == 0:
            raise ValueError("need at least one training embedding")
        self.k = min(k, len(train))
        self.emb = self._normalise(train.embeddings)
        self.latlon = np.stack([train.lat, train.lon], axis=1).astype(np.float64)
        self.country = list(train.country)

    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[I.Prediction]:
        q = self._normalise(embeddings)
        sims = q @ self.emb.T
        top = np.argpartition(-sims, self.k - 1, axis=1)[:, : self.k]
        preds = []
        for image_id, nn in zip(image_ids, top, strict=True):
            samples = self.latlon[nn]
            counts = Counter(c for c in (self.country[i] for i in nn) if c)
            total = sum(counts.values())
            probs = {c: n / total for c, n in counts.items()} if total else None
            point = tuple(sphere.mean_direction(samples))
            preds.append(I.Prediction(image_id, probs, point, samples))
        return preds
