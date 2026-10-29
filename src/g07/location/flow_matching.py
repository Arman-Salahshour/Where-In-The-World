"""Flow matching on the sphere (issue J12): the main model of the location part.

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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g07 import sphere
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
def sample_flow(net: VelocityNet, cond: np.ndarray, steps: int = 50, seed: int = 0) -> np.ndarray:
    """One sample (lat, lon) for every row of cond: start at noise, follow the velocity."""
    features = torch.as_tensor(cond, dtype=torch.float32)
    x = uniform_sphere(len(features), np.random.default_rng(seed))
    for i in range(steps):
        xyz = torch.as_tensor(sphere.latlon_to_xyz(x), dtype=torch.float32)
        t = torch.full((len(features), 1), i / steps)
        velocity = net(xyz, t, features).numpy().astype(np.float64)
        x = sphere.exp_map(x, velocity / steps)  # a small step along the velocity
    return x
