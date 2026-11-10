"""The vMF head: an MLP that maps an image embedding to a mixture of von Mises-Fisher blobs.

    VmfHead              the network, its output is the weights, centres and widths of K blobs
    VmfConfig            the settings that are tuned
    mixture_log_density  log density of points under the mixtures, in nats per steradian
    mixture_nll          the training loss, minus the mean log density at the true locations
    fit                  train on the train split, keep the epoch that is best on val
    score                NLL and distances of a trained network on a split
    VmfPredictor         wraps a trained network as a Predictor of the shared interface
    save, load           the network on disk

The network turns an embedding into K blobs. The three parts of its output become valid mixture
parameters like this:

    weights   softmax over K numbers, so they are positive and sum to 1
    centres   a 3D vector per blob, scaled to length 1, so it is a point on the sphere
    kappas    the concentration of every blob, between KAPPA_MIN and kappa_max on a log scale

Training minimises the NLL of the true location, the quantity the report scores. The best guess
is the blob centre where the density is highest. See vmf.py for the distribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from g07.interfaces import EmbeddingSet, Prediction, VmfMixture
from g07.location import sphere, vmf
from g07.location.metrics import geoscore, mean_distance_km, median_distance_km

NAME = "vmf_head"
KAPPA_MIN = 1.0  # a very wide blob


@dataclass(frozen=True)
class VmfConfig:
    """The settings of one training run. The defaults are the tuned ones."""

    k: int = 20  # blobs per image
    width: int = 1024  # units per hidden layer
    depth: int = 6  # hidden layers
    dropout: float = 0.1
    kappa_max: float = 3e4  # the narrowest blob, 1e4 is a blob of about 64 km
    lr: float = 1e-3  # peak learning rate of the one cycle schedule
    weight_decay: float = 1e-2
    batch_size: int = 256
    epochs: int = 80
    seed: int = 0


class VmfHead(nn.Module):
    """Embedding (N, D) to log weights (N, K), centres (N, K, 3) and kappas (N, K)."""

    def __init__(
        self,
        input_dim: int,
        k: int = 5,
        width: int = 512,
        depth: int = 2,
        dropout: float = 0.1,
        kappa_max: float = 1e4,
    ):
        super().__init__()
        self.k = k
        self.kappa_range = (math.log(KAPPA_MIN), math.log(kappa_max))
        self.shape = {
            "input_dim": input_dim,
            "k": k,
            "width": width,
            "depth": depth,
            "dropout": dropout,
            "kappa_max": kappa_max,
        }
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        size = input_dim
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)]
            size = width
        layers.append(nn.Linear(size, 5 * k))  # k logits, 3k centre numbers, k kappa numbers
        self.layers = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.layers(embeddings)
        k = self.k
        log_w = torch.log_softmax(out[:, :k], dim=1)
        mu = F.normalize(out[:, k : 4 * k].reshape(-1, k, 3), dim=-1)
        low, high = self.kappa_range
        kappa = (low + (high - low) * torch.sigmoid(out[:, 4 * k :])).exp()
        return log_w, mu, kappa


def mixture_log_density(
    log_w: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    """Log density of M points per image (N, M, 3) under N mixtures, shape (N, M).

    The density is per unit area of the unit sphere, so a uniform one has log density -log(4 pi).
    A blob has the density C exp(kappa (cos - 1)) with C = kappa / (2 pi (1 - exp(-2 kappa))),
    where cos is the cosine of the angle to its centre.
    """
    log_c = torch.log(kappa) - math.log(2 * math.pi) - torch.log(-torch.expm1(-2 * kappa))
    cos = torch.einsum("nkd,nmd->nmk", mu, points)
    return torch.logsumexp((log_w + log_c)[:, None, :] + kappa[:, None, :] * (cos - 1), dim=-1)


def mixture_nll(
    log_w: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Mean NLL in nats per steradian of the true unit vectors (N, 3) under the mixtures."""
    return -mixture_log_density(log_w, mu, kappa, target[:, None, :]).mean()


def best_centres(log_w: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """The blob centre of every mixture where the mixture density is highest, shape (N, 3)."""
    best = mixture_log_density(log_w, mu, kappa, mu).argmax(dim=-1)
    return mu[torch.arange(len(mu)), best]


def _points(data: EmbeddingSet) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings and (lat, lon) of the rows that have a location."""
    keep = np.flatnonzero(np.isfinite(data.lat) & np.isfinite(data.lon))
    return data.embeddings[keep], np.column_stack([data.lat[keep], data.lon[keep]])


@torch.no_grad()
def _score(model: VmfHead, embeddings, latlon, device) -> dict[str, float]:
    """NLL and the distance of the best guess on images with known locations."""
    model.eval()
    params = model(torch.as_tensor(embeddings, dtype=torch.float32, device=device))
    target = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32, device=device)
    guess = sphere.xyz_to_latlon(best_centres(*params).cpu().numpy())
    km = sphere.haversine_km(latlon, guess)
    return {
        "nll": mixture_nll(*params, target).item(),
        "median_km": median_distance_km(km),
        "mean_km": mean_distance_km(km),
        "geoscore": float(np.mean(geoscore(km))),
    }


def score(model: VmfHead, data: EmbeddingSet, device: str = "cpu") -> dict[str, float]:
    """NLL, median and mean distance of the best guess and its GeoScore on a split."""
    inputs, latlon = _points(data)
    return _score(model.to(device), inputs, latlon, device)


def fit(
    train: EmbeddingSet,
    val: EmbeddingSet,
    config: VmfConfig | None = None,
    device: str | None = None,
) -> tuple[VmfHead, list[dict]]:
    """Train on the train split and return the network of the epoch with the best val NLL.

    The second result has one dict per epoch (train_loss and the val scores) for learning curves.
    """
    config = config or VmfConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    inputs, latlon = _points(train)
    val_inputs, val_latlon = _points(val)
    if len(inputs) == 0 or len(val_inputs) == 0:
        raise ValueError("train and val need rows with a location")
    x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    y = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32, device=device)

    model = VmfHead(
        x.shape[1], config.k, config.width, config.depth, config.dropout, config.kappa_max
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps = -(-len(x) // config.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * steps, pct_start=0.1
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    history, best_nll, best_state = [], float("inf"), None
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        total = torch.zeros((), device=device)  # summed on the device, no sync per batch
        for start in range(0, len(x), config.batch_size):
            batch = order[start : start + config.batch_size]
            loss = mixture_nll(*model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(batch)
        scores = {f"val_{k}": v for k, v in _score(model, val_inputs, val_latlon, device).items()}
        history.append({"epoch": epoch + 1, "train_loss": (total / len(x)).item(), **scores})
        if scores["val_nll"] < best_nll:
            best_nll = scores["val_nll"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.cpu().eval(), history


class VmfPredictor:
    """The network as a Predictor of the shared interface: a point, samples and the density."""

    name = NAME

    def __init__(self, model: VmfHead, n_samples: int = 100, seed: int = 0):
        self.model = model.cpu().eval()
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        log_w, mu, kappa = self.model(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        weights = log_w.exp().numpy().astype(np.float64)
        weights /= weights.sum(axis=1, keepdims=True)
        centres = sphere.xyz_to_latlon(mu.numpy().astype(np.float64))  # (N, K, 2)
        kappas = kappa.numpy().astype(np.float64)
        points = sphere.xyz_to_latlon(best_centres(log_w, mu, kappa).numpy().astype(np.float64))
        return [
            Prediction(
                image_id=image_id,
                point=(float(point[0]), float(point[1])),
                samples=vmf.sample_vmf_mixture(w, c, kap, self.n_samples, self.rng),
                mixture=VmfMixture(w, c, kap),
            )
            for image_id, w, c, kap, point in zip(
                image_ids, weights, centres, kappas, points, strict=True
            )
        ]


def save(model: VmfHead, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "shape": model.shape}, path)


def load(path: str | Path) -> VmfHead:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = VmfHead(**checkpoint["shape"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
