"""A6 sanity checks: does a method's map depend on the image and on the explained class?

mean_map_similarity   rank correlation of each map with the mean map of all images.
                      High: the method shows a fixed position bias, not the image.
class_sensitivity     rank correlation between the maps for the top-1 and top-2 class.
                      High: the method ignores which class it explains.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def spearman(a, b):
    """Spearman rank correlation of two maps of any shape (ties get their mean rank)."""
    return float(spearmanr(np.ravel(a), np.ravel(b))[0])


def mean_map_similarity(maps):
    """(N, 16, 16) maps of one method -> (N,) correlation of each map with the mean map."""
    mean = maps.mean(axis=0)
    return np.array([spearman(m, mean) for m in maps])


def class_sensitivity(maps_top1, maps_top2):
    """(N, 16, 16) maps for the predicted and the second class -> (N,) correlations."""
    return np.array([spearman(a, b) for a, b in zip(maps_top1, maps_top2, strict=True)])
