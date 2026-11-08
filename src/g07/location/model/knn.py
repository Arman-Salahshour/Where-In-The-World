"""The kNN model: find the train images that look most like the query and use their locations.

    KnnModel      the stored train images and the search for the nearest ones
    KnnConfig     the settings that are tuned
    KnnPredictor  turns the neighbours into the shared Prediction: a point, the country
                  probabilities and a density (one vMF blob on every neighbour and a uniform part)

There is nothing to train. The model is the train split, so it is not saved but built again from
the stored embeddings. The search runs in blocks of queries on the GPU if there is one, so it also
works on a laptop with millions of train images, only slower.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from g07.interfaces import EmbeddingSet, Prediction, VmfMixture
from g07.location import sphere, vmf

NAME = "knn"
UNIFORM_KAPPA = 1e-9  # below 1e-8 the vMF functions treat a blob as uniform on the sphere
POINT_RULES = ("medoid", "mean")


@dataclass(frozen=True)
class KnnConfig:
    """The settings of the predictor. The defaults are the tuned ones."""

    k: int = 10  # neighbours that vote
    temperature: float = 0.02  # weight of a neighbour is softmax(similarity / temperature)
    bandwidth_km: float = 100.0  # width of the vMF blob on every neighbour (the density)
    point: str = "medoid"  # the best guess: "medoid" (a neighbour) or "mean" (their average)
    uniform_weight: float = 0.05  # share of the density spread over the whole globe

    def __post_init__(self):
        if self.point not in POINT_RULES:
            raise ValueError(f"point must be one of {POINT_RULES}")
        if not 0 <= self.uniform_weight < 1:
            raise ValueError("uniform_weight must be in [0, 1)")


class KnnModel:
    """The train images with a location, as unit vectors for the cosine similarity."""

    def __init__(self, train: EmbeddingSet, device: str | None = None):
        keep = np.isfinite(train.lat) & np.isfinite(train.lon)
        if not keep.any():
            raise ValueError("need at least one train image with a location")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        embeddings = torch.as_tensor(train.embeddings[keep], dtype=torch.float32)
        self.embeddings = F.normalize(embeddings.to(self.device), dim=-1)
        self.latlon = np.column_stack([train.lat[keep], train.lon[keep]]).astype(np.float64)
        self.countries = np.array(train.country, dtype=object)[keep]

    @torch.no_grad()
    def nearest(
        self, queries: np.ndarray, k: int, chunk: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cosine similarities (N, k) and train indices (N, k) of the k nearest images, best first.

        The queries go through in blocks, so the matrix (block x train images) stays small.
        """
        k = min(k, len(self.latlon))
        queries = F.normalize(torch.as_tensor(np.asarray(queries), dtype=torch.float32), dim=-1)
        similarities, indices = [], []
        for start in range(0, len(queries), chunk):
            block = queries[start : start + chunk].to(self.device)
            top = (block @ self.embeddings.T).topk(k, dim=-1)
            similarities.append(top.values.cpu())
            indices.append(top.indices.cpu())
        return torch.cat(similarities).numpy(), torch.cat(indices).numpy()


class KnnPredictor:
    """The model with a config as a Predictor of the shared interface."""

    name = NAME

    def __init__(self, model: KnnModel, config: KnnConfig | None = None):
        self.model = model
        self.config = config or KnnConfig()

    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        config = self.config
        similarities, indices = self.model.nearest(embeddings, config.k)
        weights = torch.softmax(torch.as_tensor(similarities) / config.temperature, dim=-1).numpy()
        kappa = vmf.kappa_from_km(config.bandwidth_km)
        predictions = []
        for image_id, weight, index in zip(image_ids, weights, indices, strict=True):
            places = self.model.latlon[index]
            mixture = self._mixture(weight, places, kappa)
            predictions.append(
                Prediction(
                    image_id=image_id,
                    country_probs=self._country_probs(weight, self.model.countries[index]),
                    point=self._point(places, weight),
                    samples=places,
                    mixture=mixture,
                )
            )
        return predictions

    def _mixture(self, weights: np.ndarray, places: np.ndarray, kappa: float) -> VmfMixture:
        """One blob on every neighbour, plus a uniform part that keeps the density above zero.

        Without the uniform part an image whose neighbours are all far from the truth gets a density
        of almost zero there, and a single such image can ruin the mean NLL. A concentration below
        1e-8 is treated as the uniform distribution on the sphere (VmfMixture needs kappa > 0).
        """
        floor = self.config.uniform_weight
        if floor == 0:
            return VmfMixture(weights.tolist(), places.tolist(), [kappa] * len(weights))
        return VmfMixture(
            [*((1 - floor) * weights).tolist(), floor],
            [*places.tolist(), [0.0, 0.0]],
            [*([kappa] * len(weights)), UNIFORM_KAPPA],
        )

    @staticmethod
    def _country_probs(weights: np.ndarray, countries: np.ndarray) -> dict[str, float] | None:
        """The weight of the neighbours of every country, as probabilities."""
        votes: dict[str, float] = defaultdict(float)
        for weight, country in zip(weights, countries, strict=True):
            if country:
                votes[country] += float(weight)
        total = sum(votes.values())
        return {country: vote / total for country, vote in votes.items()} if total else None

    def _point(self, places: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
        """The mean of the neighbours or, as default, the neighbour closest to all the others.

        The mean of places that are far apart lies in between and is wrong for all of them. The
        medoid is always one of the places, so it follows the main group of neighbours.
        """
        if self.config.point == "mean":
            return tuple(float(v) for v in sphere.mean_direction(places, weights))
        distances = sphere.haversine_km(places[:, None, :], places[None, :, :])
        return tuple(float(v) for v in places[np.argmin(distances @ weights)])