"""The coordinate regressor: an MLP that maps an image embedding to one point on the Earth.

    CoordinateRegressor   the network, its output is a unit vector, a point on the sphere
    RegressorConfig       the settings that are tuned
    chord_loss            the training loss
    fit                   train on the train split, keep the epoch that is best on val
    score                 median, mean and GeoScore of a trained network on a split
    RegressorPredictor    wraps a trained network as a Predictor of the shared interface
    save, load            the network on disk

The network predicts a 3D unit vector and not (lat, lon), so there is no jump at 180 degrees
longitude and no distortion at the poles. See sphere.py for the geometry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from g07.interfaces import EmbeddingSet, Prediction
from g07.location import sphere
from g07.location.metrics import geoscore, mean_distance_km, median_distance_km

NAME = "coordinate_regressor"


@dataclass(frozen=True)
class RegressorConfig:
    """The settings of one training run. The defaults are the tuned ones."""

    width: int = 512  # units per hidden layer
    depth: int = 2  # hidden layers, 0 is a linear regression
    dropout: float = 0.1
    lr: float = 1e-3  # peak learning rate of the one cycle schedule
    weight_decay: float = 1e-2
    batch_size: int = 512
    epochs: int = 40
    loss_power: float = 1.0  # 1 follows the distance (median), 2 the squared distance (mean)
    seed: int = 0


class CoordinateRegressor(nn.Module):
    """Embedding (N, D) to points (N, 3) on the unit sphere."""

    def __init__(self, input_dim: int, width: int = 512, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        self.shape = {"input_dim": input_dim, "width": width, "depth": depth, "dropout": dropout}
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        size = input_dim
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)]
            size = width
        layers.append(nn.Linear(size, 3))
        self.layers = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.layers(embeddings), dim=-1)


def chord_loss(predicted: torch.Tensor, target: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Mean of (chord length) ** power between unit vectors (N, 3).

    The chord is 2 sin(angle / 2), so it grows with the great circle distance and is almost equal
    to the angle in radians for small errors. power 1 makes the network look for the median of
    the possible places, power 2 for their mean, which is a point in between that may be wrong.
    The small constant keeps the gradient finite when the prediction is exact.
    """
    chord = torch.sqrt(((predicted - target) ** 2).sum(dim=-1) + 1e-9)
    return (chord**power).mean()


def _points(data: EmbeddingSet) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings and (lat, lon) of the rows that have a location."""
    keep = np.flatnonzero(np.isfinite(data.lat) & np.isfinite(data.lon))
    return data.embeddings[keep], np.column_stack([data.lat[keep], data.lon[keep]])


@torch.no_grad()
def _score(model: CoordinateRegressor, embeddings, latlon, device) -> dict[str, float]:
    """Median and mean distance in km and the mean GeoScore on images with known locations."""
    model.eval()
    xyz = model(torch.as_tensor(embeddings, device=device)).cpu().numpy()
    km = sphere.haversine_km(latlon, sphere.xyz_to_latlon(xyz))
    return {
        "median_km": median_distance_km(km),
        "mean_km": mean_distance_km(km),
        "geoscore": float(np.mean(geoscore(km))),
    }


def score(model: CoordinateRegressor, data: EmbeddingSet, device: str = "cpu") -> dict[str, float]:
    """Median and mean distance in km and the mean GeoScore of the model on a split."""
    inputs, latlon = _points(data)
    return _score(model.to(device), inputs, latlon, device)


def fit(
    train: EmbeddingSet,
    val: EmbeddingSet,
    config: RegressorConfig | None = None,
    device: str | None = None,
) -> tuple[CoordinateRegressor, list[dict]]:
    """Train on the train split and return the network of the epoch with the best val median.

    The second result has one dict per epoch (train_loss and the val scores) for learning curves.
    """
    config = config or RegressorConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    inputs, latlon = _points(train)
    val_inputs, val_latlon = _points(val)
    if len(inputs) == 0 or len(val_inputs) == 0:
        raise ValueError("train and val need rows with a location")
    x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    y = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32, device=device)

    model = CoordinateRegressor(x.shape[1], config.width, config.depth, config.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps = -(-len(x) // config.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * steps, pct_start=0.1
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    history, best_median, best_state = [], float("inf"), None
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        total = 0.0
        for start in range(0, len(x), config.batch_size):
            batch = order[start : start + config.batch_size]
            loss = chord_loss(model(x[batch]), y[batch], config.loss_power)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
        scores = {f"val_{k}": v for k, v in _score(model, val_inputs, val_latlon, device).items()}
        history.append({"epoch": epoch + 1, "train_loss": total / len(x), **scores})
        if scores["val_median_km"] < best_median:
            best_median = scores["val_median_km"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.cpu().eval(), history


class RegressorPredictor:
    """The network as a Predictor of the shared interface: one best guess per image."""

    name = NAME

    def __init__(self, model: CoordinateRegressor):
        self.model = model.cpu().eval()

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        xyz = self.model(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        latlon = sphere.xyz_to_latlon(xyz.numpy())
        return [
            Prediction(image_id=image_id, point=(float(lat), float(lon)))
            for image_id, (lat, lon) in zip(image_ids, latlon, strict=True)
        ]


def save(model: CoordinateRegressor, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "shape": model.shape}, path)


def load(path: str | Path) -> CoordinateRegressor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = CoordinateRegressor(**checkpoint["shape"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
