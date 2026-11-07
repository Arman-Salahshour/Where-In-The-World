"""Countries as seen by the train images: where a country is and which country a point is in.

    CountryMap.centre_of     the point that stands for a country (the mean of its train images)
    CountryMap.country_of    the country of the nearest train image

Both come from the labelled train split, so no border data is needed. This is a good enough
answer for a metric, but near a border the nearest image can be on the wrong side, and a centre
can lie outside an oddly shaped country (Chile, or France with its islands).
"""

from __future__ import annotations

import numpy as np

from g07.interfaces import EmbeddingSet
from g07.location import sphere


class CountryMap:
    """Built once from a split that has locations and countries, usually the train split."""

    def __init__(self, data: EmbeddingSet):
        known = [i for i, c in enumerate(data.country) if c]
        latlon = np.column_stack([data.lat[known], data.lon[known]])
        keep = np.isfinite(latlon).all(axis=1)
        if not keep.any():
            raise ValueError("need rows with a country and a location")
        latlon = latlon[keep]
        self._labels = np.array([data.country[known[i]] for i in np.flatnonzero(keep)])
        self._xyz = sphere.latlon_to_xyz(latlon).astype(np.float32)
        self.names = sorted(set(self._labels))
        self._centres = {
            name: tuple(float(v) for v in sphere.mean_direction(latlon[self._labels == name]))
            for name in self.names
        }

    def centre_of(self, country: str) -> tuple[float, float]:
        """(lat, lon) of the mean location of the train images of this country."""
        return self._centres[country]

    def country_of(self, latlon: np.ndarray, chunk: int = 64) -> list[str]:
        """Country of the nearest train image for each (lat, lon) in (N, 2)."""
        xyz = sphere.latlon_to_xyz(np.asarray(latlon, dtype=np.float64)).astype(np.float32)
        nearest = []
        for start in range(0, len(xyz), chunk):
            similarity = xyz[start : start + chunk] @ self._xyz.T  # largest = nearest
            nearest.append(similarity.argmax(axis=1))
        return [str(c) for c in self._labels[np.concatenate(nearest)]] if nearest else []
