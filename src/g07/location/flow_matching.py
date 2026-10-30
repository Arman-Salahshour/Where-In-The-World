"""Flow matching on the sphere: the main model of the location part.

Idea. A flow moves every point of an easy distribution (uniform noise on the globe) to a point
of the distribution we want (where was this image taken). A network learns the velocity of this
movement. Sampling a location means: draw noise, then follow the velocity.

Training is plain regression. For a true location x1, a noise point x0 and a time t in (0, 1):
    x_t = the point at fraction t on the shortest path (geodesic) from x0 to x1
    u_t = the velocity of that path at time t, it points from x_t to x1
    the network gets (x_t, t, image embedding) and must predict u_t. Loss: mean squared error.

The geometry (geodesic, log_map, exp_map) comes from sphere.py. The network works with unit
vectors (x, y, z) and torch tensors, the sphere functions with (lat, lon) in degrees.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g07 import sphere
from g07.interfaces import Prediction
from g07.location.networks import Mlp

TIME_FREQUENCIES = 4
TIME_DIM = 1 + 2 * TIME_FREQUENCIES
T_MAX = 1.0 - 1e-6  # t is drawn below 1: the velocity formula divides by 1 - t


def uniform_sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    """n points (lat, lon) drawn uniformly from the globe (a vMF with kappa 0 is uniform)."""
    return sphere.sample_vmf(np.zeros(2), 0.0, n, rng)


def path_sample(
    x0_latlon: np.ndarray, x1_latlon: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Point and velocity at time t (shape (N,)) on the shortest path from x0 to x1.

    x_t = sphere.geodesic(x0, x1, t) is the point, returned as a unit vector (N, 3).
    u_t = log_map(x_t, x1) / (1 - t) is the velocity: log_map is the tangent vector from x_t to
    x1, and the rest of the path takes the time 1 - t, so the speed is the angle between x0 and
    x1. u_t is tangent to the sphere at x_t, returned as a vector (N, 3)."""
    xt_latlon = sphere.geodesic(x0_latlon, x1_latlon, t)
    velocity = sphere.log_map(xt_latlon, x1_latlon) / (1.0 - t)[:, None]
    return sphere.latlon_to_xyz(xt_latlon), velocity


# The network


def time_features(t: torch.Tensor) -> torch.Tensor:
    """t (N, 1) as [t, sin and cos of a few frequencies], better learning signal."""
    freqs = 2 * math.pi * torch.arange(1, TIME_FREQUENCIES + 1, device=t.device)
    angles = t * freqs
    return torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=-1)


class VelocityNet(nn.Module):
    """Predicts the velocity at point x and time t, given the condition (the image embedding)."""

    def __init__(self, cond_dim: int, hidden=(512, 512, 256), dropout: float = 0.0):
        super().__init__()
        self.cond_norm = nn.LayerNorm(cond_dim)
        self.net = Mlp(3 + TIME_DIM + cond_dim, 3, hidden, dropout)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        v = self.net(torch.cat([x, time_features(t), self.cond_norm(cond)], dim=-1))
        return v - (v * x).sum(-1, keepdim=True) * x  # keep only the part tangent to the sphere


# Training and sampling


def fit_flow(
    cond: np.ndarray,
    latlon: np.ndarray,
    hidden=(512, 512, 256),
    steps: int = 5000,
    lr: float = 1e-3,
    batch_size: int = 512,
    seed: int = 0,
    verbose: bool = False,
) -> VelocityNet:
    """Train on (condition, true (lat, lon)) pairs, for a number of mini batch steps.
    Every step draws new noise and new times, so there are no epochs."""
    rng = np.random.default_rng(seed)
    features = torch.as_tensor(cond, dtype=torch.float32)
    targets = np.asarray(latlon, dtype=np.float64)
    net = VelocityNet(features.shape[1], hidden)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    size = min(batch_size, len(targets))

    for step in range(steps):
        idx = rng.integers(len(targets), size=size)
        x0 = uniform_sphere(size, rng)
        t = rng.uniform(0.0, T_MAX, size)
        xt, ut = path_sample(x0, targets[idx], t)
        predicted = net(
            torch.as_tensor(xt, dtype=torch.float32),
            torch.as_tensor(t[:, None], dtype=torch.float32),
            features[idx],
        )
        loss = F.mse_loss(predicted, torch.as_tensor(ut, dtype=torch.float32))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if verbose and (step % 500 == 0 or step == steps - 1):
            print(f"  step {step + 1:5d}/{steps}  loss {loss.item():.4f}")
    return net.eval()


@torch.no_grad()
def velocity_at(net: VelocityNet, x_latlon: np.ndarray, t: float, cond: torch.Tensor) -> np.ndarray:
    """Velocity (N, 3) of the flow at the points x (lat, lon) and time t."""
    xyz = torch.as_tensor(sphere.latlon_to_xyz(x_latlon), dtype=torch.float32)
    times = torch.full((len(xyz), 1), t)
    return net(xyz, times, cond).numpy().astype(np.float64)


@torch.no_grad()
def sample_flow(
    net: VelocityNet, cond: np.ndarray, steps: int = 50, rng: np.random.Generator | None = None
) -> np.ndarray:
    """One sample (lat, lon) for every row of cond: start at noise, follow the velocity."""
    rng = np.random.default_rng() if rng is None else rng
    features = torch.as_tensor(cond, dtype=torch.float32)
    x = uniform_sphere(len(features), rng)
    for i in range(steps):
        velocity = velocity_at(net, x, i / steps, features)
        x = sphere.exp_map(x, velocity / steps)  # a small step along the velocity
    return x


# Density


def tangent_basis(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two unit vectors orthogonal to each point x (N, 3) and to each other."""
    z_axis = torch.tensor([0.0, 0.0, 1.0]).expand_as(x)
    x_axis = torch.tensor([1.0, 0.0, 0.0]).expand_as(x)
    helper = torch.where(x[:, 2:3].abs() < 0.9, z_axis, x_axis)
    first = F.normalize(torch.cross(x, helper, dim=-1), dim=-1)
    return first, torch.cross(x, first, dim=-1)


@torch.no_grad()
def divergence_at(
    net: VelocityNet, x_latlon: np.ndarray, t: float, cond: torch.Tensor
) -> np.ndarray:
    """Divergence of the velocity field on the sphere (N,): how fast the flow spreads out.

    On the sphere only the two tangent directions count. For each of them,
    e is a unit vector in that direction and the Jacobian times e is the change
    of the velocity when x moves along e.
    The divergence is the sum of e. (J, e) over the two directions (a trace, computed exactly)."""
    xyz = torch.as_tensor(sphere.latlon_to_xyz(x_latlon), dtype=torch.float32)
    times = torch.full((len(xyz), 1), t)

    def velocity(point: torch.Tensor) -> torch.Tensor:
        return net(point, times, cond)

    total = torch.zeros(len(xyz))
    for direction in tangent_basis(xyz):
        _, change = torch.func.jvp(velocity, (xyz,), (direction,))
        total += (change * direction).sum(-1)
    return total.numpy().astype(np.float64)


def log_density_batch(
    net: VelocityNet, cond: np.ndarray, latlon: np.ndarray, steps: int
) -> np.ndarray:
    """Log density of the flow at the points, per steredian.
    Walk from t = 1 back to the noise at t = 0 (backwards along the velocity).
    The density changes along the way by minus the divergence, and the noise has the uniform
    density 1 / (4 pi):
        log p(x) = log(1 / 4 pi) - integral of the divergence over t.
    Midpoint rule: the divergence is taken halfway through each step."""
    features = torch.as_tensor(cond, dtype=torch.float32)
    x = np.asarray(latlon, dtype=np.float64)
    h = 1.0 / steps
    integral = np.zeros(len(x))
    for i in range(steps):
        t = 1.0 - i * h
        halfway = sphere.exp_map(x, -0.5 * h * velocity_at(net, x, t, features))
        integral += h * divergence_at(net, halfway, t - 0.5 * h, features)
        x = sphere.exp_map(x, -h * velocity_at(net, halfway, t - 0.5 * h, features))
    return -math.log(4 * math.pi) - integral


def flow_log_density(
    net: VelocityNet,
    cond: np.ndarray,
    latlon: np.ndarray,
    steps: int = 100,
    batch_size: int = 5000,
) -> np.ndarray:
    """Log density of the float (per steredian) at one (lat, lon) per row of cond. Batched."""
    parts = [
        log_density_batch(net, cond[i : i + batch_size], latlon[i : i + batch_size], steps)
        for i in range(0, len(latlon), batch_size)
    ]
    return np.concatenate(parts)


# Predictions


def medoid(samples: np.ndarray) -> tuple[float, float]:
    """The sample with the smalles total distance to all ohter samples, as (lat, lon).
    It is the best single guess for the error in km, and always a location the flow produces."""
    distances = sphere.haversine_km(samples[:, None, :], samples[None, :, :])
    lat, lon = samples[distances.sum(axis=1).argmin()]
    return float(lat), float(lon)


class FlowPredictor:
    """Predictor contract: n_samples locations per image from the flow, and their medoid as point.

    There is no mixture, the density of the flow is computed separately."""

    name = "flow_matching"

    def __init__(
        self,
        net: VelocityNet,
        n_samples: int = 100,
        steps: int = 50,
        images_per_batch: int = 200,
        seed: int = 0,
    ):
        self.net = net.cpu().eval()
        self.n_samples = n_samples
        self.steps = steps
        self.images_per_batch = images_per_batch
        self.rng = np.random.default_rng(seed)

    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        predictions = []
        for start in range(0, len(image_ids), self.images_per_batch):
            batch = embeddings[start : start + self.images_per_batch]
            batch_ids = image_ids[start : start + len(batch)]
            repeated = np.repeat(batch, self.n_samples, axis=0)  # every image n_samples times
            samples = sample_flow(self.net, repeated, self.steps, self.rng)
            samples = samples.reshape(len(batch), self.n_samples, 2)
            for image_id, image_samples in zip(batch_ids, samples, strict=True):
                predictions.append(
                    Prediction(image_id, point=medoid(image_samples), samples=image_samples)
                )
        return predictions
