"""Riemannian flow matching on the sphere, after Dufour et al. (2025).

    FlowNet        the network, it predicts a velocity on the sphere
    FlowConfig     the settings of the training
    SamplingConfig the settings of using a trained network, they need no training
    kappa          the noise schedule, how far the path from the true location to the noise has gone
    path_sample    a point on that path and the velocity the network has to predict there
    fit            train on the train split and return the network with the averaged weights
    sample         move noise points to locations with the network, guided by the image
    log_density    log density of given locations under the predicted distribution
    sample_with_log_density   samples together with their own log density
    score          distances of the best guess of a trained network on a split
    FlowPredictor  wraps a trained network as a Predictor of the shared interface
    save, load     the network on disk

Training. A true location x0 and a uniform noise point w on the globe are joined by the shortest
path (a geodesic). The point at noise level kappa is x_t = exp_x0(kappa(t) log_x0(w)). The network
gets x_t, kappa(t) and the image embedding and has to predict the velocity of the path at x_t.

Sampling. Start from noise and follow the predicted velocity back to the true location in a few
steps. Every start point gives one sample, so many samples show the places the image could be from.
The image can be dropped in training, so the network also learns the unconditional velocity. With
it a guidance scale g sharpens the prediction: v = v_image + g (v_image - v_none).

Density. The flow carries the uniform noise to the true locations, so the density at a location
follows from the change of volume along the way (paper Proposition 1): log p(y) = -log(4 pi) plus
the integral of the divergence of the velocity along the path from y to the noise. The divergence
on the sphere is exact, from two directional derivatives of the network. The same integral along
a sampling path gives the log density of a sample.

The network is a stack of residual MLP blocks. The noise level and the image control every block
through an adaptive layer norm and a gate (in the style of DiT, Peebles and Xie 2023).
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
from torch.func import jvp
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from g07.interfaces import EmbeddingSet, Prediction
from g07.location import sphere
from g07.location.metrics import distance_summary

NAME = "flow_matching"
TIME_FREQUENCIES = 16  # sines and cosines of the noise level
CHECK_IMAGES = 2000  # val images for the distance after every epoch
LOSS_IMAGES = 20_000  # val images for the val loss after every epoch


@dataclass(frozen=True)
class FlowConfig:
    """The settings of one training run. The defaults are the tuned ones."""

    width: int = 768  # units of the residual stream
    depth: int = 12  # residual blocks
    condition_dropout: float = 0.1  # share of training images where the image is hidden
    alpha: float = -3.0  # the two numbers of the skewed sigmoid schedule
    beta: float = 3.0
    lr: float = 4e-4  # peak learning rate
    weight_decay: float = 0.1
    batch_size: int = 2048
    epochs: int = 80
    warmup_steps: int = 500
    ema: float = 0.999  # decay of the averaged weights that are used after training
    grad_clip: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class SamplingConfig:
    """How a trained network is used. None of these needs a new training."""

    n_samples: int = 32  # samples per image, the best guess is their medoid
    steps: int = 16  # steps of one sample
    guidance: float = 0.0  # 0 is no guidance, larger numbers give sharper samples
    density_steps: int = 64  # steps of the integral for the density at the true location
    entropy_samples: int = 8  # samples per image for the localizability
    entropy_steps: int = 32  # steps of those samples


CHECK = SamplingConfig(n_samples=8, steps=16)  # the quick check on val after every epoch


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def kappa(t: torch.Tensor, alpha: float = -3.0, beta: float = 3.0) -> torch.Tensor:
    """Noise schedule (paper Eq. 15): 0 at the true location (t = 0), 1 at the noise (t = 1).

    A skewed sigmoid. It changes slowly at both ends, so many training samples are almost the true
    location or almost pure noise. beta sets the balance: with beta = 3, 19% of the samples have a
    noise level below 0.1 and 19% above 0.9, with beta = 7 it is 12% and 48%.
    """
    low, high = _sigmoid(alpha), _sigmoid(beta)
    return (low - torch.sigmoid(alpha + t * (beta - alpha))) / (low - high)


def kappa_rate(t: torch.Tensor, alpha: float = -3.0, beta: float = 3.0) -> torch.Tensor:
    """The derivative of kappa with respect to t."""
    s = torch.sigmoid(alpha + t * (beta - alpha))
    return -(beta - alpha) * s * (1 - s) / (_sigmoid(alpha) - _sigmoid(beta))


def to_tangent(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Remove the part of v (N, 3) that points away from the sphere at the unit vectors x."""
    return v - (v * x).sum(-1, keepdim=True) * x


def exp_map(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Walk from the unit vectors x along the tangent vectors w on the sphere."""
    length = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.cos(length) * x + torch.sin(length) * w / length


def path_sample(
    x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor, alpha: float = -3.0, beta: float = 3.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A point on the geodesic from the true locations x0 to the noise, and its velocity.

    Input:
        x0, noise: unit vectors, shape (N, 3)
        t: times in [0, 1], shape (N,)

    Output:
        x_t:      the point at noise level kappa(t), shape (N, 3)
        velocity: how fast x_t moves when t grows, a tangent vector at x_t, shape (N, 3)
        level:    kappa(t), shape (N,)
    """
    cos = (x0 * noise).sum(-1, keepdim=True)
    tangent = noise - cos * x0
    sin = tangent.norm(dim=-1, keepdim=True)
    angle = torch.atan2(sin, cos)  # the distance from x0 to the noise on the unit sphere
    direction = tangent / sin.clamp_min(1e-9)
    level = kappa(t, alpha, beta)[:, None]
    rate = kappa_rate(t, alpha, beta)[:, None]
    phase = level * angle
    x_t = torch.cos(phase) * x0 + torch.sin(phase) * direction
    velocity = rate * angle * (-torch.sin(phase) * x0 + torch.cos(phase) * direction)
    return x_t, velocity, level.squeeze(-1)


class Block(nn.Module):
    """x + gate * MLP(AdaLN(x)). Shift, scale and gate come from the conditioning and start at 0."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.modulation = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.modulation(cond).chunk(3, dim=-1)
        normed = F.layer_norm(h, h.shape[-1:]) * (1 + scale) + shift
        return h + gate * self.mlp(normed)


class FlowNet(nn.Module):
    """Point (N, 3), noise level (N,) and embedding (N, D) to a velocity (N, 3)."""

    def __init__(self, input_dim: int, width: int = 512, depth: int = 12):
        super().__init__()
        self.shape = {"input_dim": input_dim, "width": width, "depth": depth}
        self.norm_in = nn.LayerNorm(input_dim)
        self.image = nn.Linear(input_dim, width)
        self.null = nn.Parameter(torch.zeros(width))  # stands in for the image when it is hidden
        self.time = nn.Sequential(
            nn.Linear(2 * TIME_FREQUENCIES, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.register_buffer(
            "frequencies", 2 * math.pi * torch.logspace(0, 2, TIME_FREQUENCIES), persistent=False
        )
        self.embed = nn.Linear(3, width)
        self.first = nn.Linear(width, 2 * width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.last = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, 3)
        for layer in (self.first, self.last, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        level: torch.Tensor,
        embeddings: torch.Tensor,
        hide: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """hide (N,) marks the rows where the image is hidden, for guidance."""
        image = self.image(self.norm_in(embeddings))
        if hide is not None:
            image = torch.where(hide[:, None], self.null, image)
        angles = level[:, None] * self.frequencies
        time = self.time(torch.cat([angles.sin(), angles.cos()], dim=-1))
        cond = F.silu(time + image)
        shift, scale = self.first(cond).chunk(2, dim=-1)
        h = F.layer_norm(self.embed(x), (self.embed.out_features,)) * (1 + scale) + shift
        for block in self.blocks:
            h = block(h, cond)
        shift, scale = self.last(cond).chunk(2, dim=-1)
        return self.out(F.layer_norm(h, h.shape[-1:]) * (1 + scale) + shift)


def _autocast(device) -> torch.autocast:
    device = torch.device(device)
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _velocity(
    model: FlowNet, x: torch.Tensor, level: torch.Tensor, embeddings: torch.Tensor, guidance: float
) -> torch.Tensor:
    """The predicted velocity at the points x, with classifier free guidance if guidance > 0."""
    with _autocast(x.device):
        v = model(x, level, embeddings).float()
        if guidance > 0:
            hide = torch.ones(len(x), dtype=torch.bool, device=x.device)
            v = v + guidance * (v - model(x, level, embeddings, hide).float())
    return to_tangent(v, x)


@torch.no_grad()
def sample(
    model: FlowNet,
    embeddings: torch.Tensor,
    n: int = 32,
    steps: int = 16,
    guidance: float = 0.0,
    alpha: float = -3.0,
    beta: float = 3.0,
    generator: torch.Generator | None = None,
    return_path: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """n samples per image: unit vectors of shape (N, n, 3).

    Every sample starts at a uniform point on the globe and is moved to a location with `steps`
    equal steps in t, from 1 to 0. A step is a straight move along the predicted velocity, made on
    the sphere with the exponential map.

    With return_path the result is (samples, path). The path has shape (N, n, steps + 1, 3) and
    holds every sample at every step, from its noise point to its final location.
    """
    model.eval()
    device = embeddings.device
    cond = embeddings.repeat_interleave(n, dim=0)
    x = F.normalize(torch.randn(len(cond), 3, device=device, generator=generator), dim=-1)
    step = 1.0 / steps
    path = [x]
    for i in range(steps):
        t = torch.full((len(x),), 1.0 - i * step, device=device)
        v = _velocity(model, x, kappa(t, alpha, beta), cond, guidance)
        x = exp_map(x, -step * v)
        if return_path:
            path.append(x)
    samples = x.reshape(len(embeddings), n, 3)
    if return_path:
        return samples, torch.stack(path, dim=1).reshape(len(embeddings), n, steps + 1, 3)
    return samples


def tangent_basis(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two orthogonal unit vectors (N, 3) in the tangent plane at each unit vector x (N, 3)."""
    up = torch.tensor([0.0, 0.0, 1.0], dtype=x.dtype, device=x.device)
    side = torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype, device=x.device)
    helper = torch.where(x[:, 2:3].abs() < 0.9, up, side)
    e1 = F.normalize(torch.cross(x, helper, dim=-1), dim=-1)
    return e1, torch.cross(x, e1, dim=-1)


def _velocity_and_divergence(
    model: FlowNet, x: torch.Tensor, t: float, embeddings: torch.Tensor, alpha: float, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The velocity at the points x (N, 3) and its divergence on the sphere, both exact.

    The divergence is the sum over the two tangent directions e of e . (derivative of v along e).
    """
    level = kappa(torch.full((len(x),), t, device=x.device), alpha, beta)

    def field(point: torch.Tensor) -> torch.Tensor:
        return to_tangent(model(point, level, embeddings), point)

    e1, e2 = tangent_basis(x)
    v, d1 = jvp(field, (x,), (e1,))
    _, d2 = jvp(field, (x,), (e2,))
    return v, (e1 * d1).sum(-1) + (e2 * d2).sum(-1)


def _integrate(
    model: FlowNet,
    x: torch.Tensor,
    embeddings: torch.Tensor,
    start: float,
    end: float,
    steps: int,
    alpha: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move the points x from t = start to t = end along the velocity (midpoint rule).

    Returns the end points and the integral of the divergence of the velocity over t in [0, 1]
    along the way, which is what the density needs.
    """
    h = (end - start) / steps
    total = torch.zeros(len(x), device=x.device)
    for i in range(steps):
        t = start + i * h
        v, _ = _velocity_and_divergence(model, x, t, embeddings, alpha, beta)
        middle = F.normalize(x + 0.5 * h * v, dim=-1)
        v, divergence = _velocity_and_divergence(
            model, middle, t + 0.5 * h, embeddings, alpha, beta
        )
        x = F.normalize(x + h * v, dim=-1)
        total += abs(h) * divergence
    return x, total


def log_density(
    model: FlowNet,
    embeddings: torch.Tensor,
    points: torch.Tensor,
    steps: int = 64,
    alpha: float = -3.0,
    beta: float = 3.0,
) -> torch.Tensor:
    """Log density in nats per steradian of the unit vectors points (N, 3) given embeddings (N, D).

    A uniform density has the value -log(4 pi), about -2.53. Without guidance. More steps make the
    integral more exact and cost time.
    """
    model.eval()
    _, divergence = _integrate(model, points, embeddings, 0.0, 1.0, steps, alpha, beta)
    return divergence - math.log(4 * math.pi)


def sample_with_log_density(
    model: FlowNet,
    embeddings: torch.Tensor,
    n: int = 8,
    steps: int = 32,
    alpha: float = -3.0,
    beta: float = 3.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """n samples per image (N, n, 3) and the log density of each sample (N, n), no guidance."""
    model.eval()
    cond = embeddings.repeat_interleave(n, dim=0)
    noise = F.normalize(torch.randn(len(cond), 3, device=cond.device, generator=generator), dim=-1)
    x, divergence = _integrate(model, noise, cond, 1.0, 0.0, steps, alpha, beta)
    shape = (len(embeddings), n)
    return x.reshape(*shape, 3), (divergence - math.log(4 * math.pi)).reshape(shape)


@torch.no_grad()
def _guess(model, embeddings, device, sampling, config, seed, batch=512):
    """The best guess (medoid of the samples) as (lat, lon) for every row of embeddings."""
    generator = torch.Generator(device).manual_seed(seed)
    guesses = []
    for start in range(0, len(embeddings), batch):
        chunk = torch.as_tensor(
            embeddings[start : start + batch], dtype=torch.float32, device=device
        )
        drawn = sample(
            model,
            chunk,
            sampling.n_samples,
            sampling.steps,
            sampling.guidance,
            config.alpha,
            config.beta,
            generator,
        )
        places = sphere.xyz_to_latlon(drawn.cpu().numpy().astype(np.float64))  # (N, n, 2)
        guesses.append(sphere.medoid(places))
    return np.concatenate(guesses)


def _distances(model, embeddings, latlon, device, sampling, config, seed):
    guess = _guess(model, embeddings, device, sampling, config, seed)
    return distance_summary(sphere.haversine_km(latlon, guess))


@torch.no_grad()
def _log_density(model, embeddings, latlon, device, steps, config, batch=512) -> np.ndarray:
    """Log density at the (lat, lon) of every row of embeddings, in nats per steradian."""
    points = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32)
    out = []
    for start in range(0, len(points), batch):
        part = slice(start, start + batch)
        chunk = torch.as_tensor(np.asarray(embeddings[part]), dtype=torch.float32, device=device)
        out.append(
            log_density(
                model, chunk, points[part].to(device), steps, config.alpha, config.beta
            ).cpu()
        )
    return torch.cat(out).numpy().astype(np.float64)


def score(
    model: FlowNet,
    data: EmbeddingSet,
    device: str = "cpu",
    sampling: SamplingConfig | None = None,
    config: FlowConfig | None = None,
    seed: int = 0,
    density_images: int = 0,
) -> dict[str, float]:
    """Median and mean distance of the best guess and its GeoScore on a split.

    With density_images > 0 the dict also has the NLL on that many images. The density integral
    is slower than a sample, so it is meant for a part of the split.
    """
    sampling, config = sampling or SamplingConfig(), config or FlowConfig()
    inputs, latlon = data.located()
    model = model.to(device)
    result = _distances(model, inputs, latlon, device, sampling, config, seed)
    if density_images:
        n = density_images
        found = _log_density(model, inputs[:n], latlon[:n], device, sampling.density_steps, config)
        result["nll"] = float(-found.mean())
    return result


def _loss(model, embeddings, x0, config, drop, generator=None) -> torch.Tensor:
    """Mean squared distance between the predicted and the true velocity."""
    n, device = len(x0), x0.device
    noise = F.normalize(torch.randn(n, 3, device=device, generator=generator), dim=-1)
    t = torch.rand(n, device=device, generator=generator)
    x_t, velocity, level = path_sample(x0, noise, t, config.alpha, config.beta)
    hide = torch.rand(n, device=device, generator=generator) < drop if drop > 0 else None
    with _autocast(device):
        predicted = model(x_t, level, embeddings, hide).float()
    return (to_tangent(predicted, x_t) - velocity).pow(2).sum(-1).mean()


@torch.no_grad()
def _val_loss(model, x, y, config, batch=4096) -> float:
    """Loss on val with the same noise and times every time, so epochs can be compared."""
    model.eval()
    generator = torch.Generator(x.device).manual_seed(0)
    total = 0.0
    for start in range(0, len(x), batch):
        part = slice(start, start + batch)
        total += _loss(model, x[part], y[part], config, 0.0, generator).item() * len(y[part])
    return total / len(x)


def _lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup, then a cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on the weight matrices only, not on biases and the null vector."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": other, "weight_decay": 0.0},
    ]


def fit(
    train: EmbeddingSet,
    val: EmbeddingSet,
    config: FlowConfig | None = None,
    device: str | None = None,
) -> tuple[FlowNet, list[dict]]:
    """Train on the train split and return the network with the averaged weights of the end.

    The second result has one dict per epoch: train_loss, val_loss and the val distance of the
    best guess on a fixed subset of val, for learning curves.
    """
    config = config or FlowConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    inputs, latlon = train.located()
    val_inputs, val_latlon = val.located()
    if len(inputs) == 0 or len(val_inputs) == 0:
        raise ValueError("train and val need rows with a location")
    x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    y = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32, device=device)
    val_x = torch.as_tensor(val_inputs[:LOSS_IMAGES], dtype=torch.float32, device=device)
    val_y = torch.as_tensor(
        sphere.latlon_to_xyz(val_latlon[:LOSS_IMAGES]), dtype=torch.float32, device=device
    )

    model = FlowNet(x.shape[1], config.width, config.depth).to(device)
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.ema))
    optimizer = torch.optim.AdamW(
        _parameter_groups(model, config.weight_decay), lr=config.lr, betas=(0.9, 0.999)
    )
    steps = -(-len(x) // config.batch_size)
    total = config.epochs * steps
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_factor(step, config.warmup_steps, total)
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    history = []
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        running = torch.zeros((), device=device)  # summed on the device, no sync per batch
        for start in range(0, len(x), config.batch_size):
            batch = order[start : start + config.batch_size]
            loss = _loss(model, x[batch], y[batch], config, config.condition_dropout)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            schedule.step()
            averaged.update_parameters(model)
            running += loss.detach() * len(batch)
        distances = _distances(
            averaged.module,
            val_inputs[:CHECK_IMAGES],
            val_latlon[:CHECK_IMAGES],
            device,
            CHECK,
            config,
            seed=0,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": (running / len(x)).item(),
                "val_loss": _val_loss(averaged.module, val_x, val_y, config),
                "val_median_km": distances["median_km"],
                "val_mean_km": distances["mean_km"],
                "val_geoscore": distances["geoscore"],
            }
        )
    return averaged.module.cpu().eval(), history


class FlowPredictor:
    """The network as a Predictor of the shared interface: samples and the best guess.

    It also has log_density and localizability, which the scoring uses for the nll and
    localizability rows.
    """

    name = NAME

    def __init__(
        self,
        model: FlowNet,
        config: FlowConfig | None = None,
        sampling: SamplingConfig | None = None,
        seed: int = 0,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.config = config or FlowConfig()
        self.sampling = sampling or SamplingConfig()
        self.generator = torch.Generator(self.device).manual_seed(seed)

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        s, predictions = self.sampling, []
        for start in range(0, len(embeddings), 512):
            drawn = sample(
                self.model,
                self._tensor(embeddings[start : start + 512]),
                s.n_samples,
                s.steps,
                s.guidance,
                self.config.alpha,
                self.config.beta,
                self.generator,
            )
            places = sphere.xyz_to_latlon(drawn.cpu().numpy().astype(np.float64))  # (N, n, 2)
            points = sphere.medoid(places)
            for image_id, point, where in zip(
                image_ids[start : start + 512], points, places, strict=True
            ):
                predictions.append(
                    Prediction(
                        image_id=image_id, point=(float(point[0]), float(point[1])), samples=where
                    )
                )
        return predictions

    def log_density(self, embeddings: np.ndarray, latlon: np.ndarray) -> np.ndarray:
        """Log density in nats per steradian at the given (lat, lon) of every image, shape (N,)."""
        steps = self.sampling.density_steps
        return _log_density(self.model, embeddings, latlon, self.device, steps, self.config)

    @torch.no_grad()
    def localizability(self, embeddings: np.ndarray) -> np.ndarray:
        """The negative entropy of the predicted density of every image, shape (N,).

        The mean log density at samples from the density, a Monte Carlo estimate of the integral
        of p log p (paper Eq. 19). Higher means the image points to fewer places.
        """
        out = []
        for start in range(0, len(embeddings), 512):
            _, logp = sample_with_log_density(
                self.model,
                self._tensor(embeddings[start : start + 512]),
                self.sampling.entropy_samples,
                self.sampling.entropy_steps,
                self.config.alpha,
                self.config.beta,
                self.generator,
            )
            out.append(logp.mean(dim=1).cpu())
        return torch.cat(out).numpy().astype(np.float64)

    def _tensor(self, embeddings: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(embeddings), dtype=torch.float32, device=self.device)


def save(model: FlowNet, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "shape": model.shape}, path)


def load(path: str | Path) -> FlowNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FlowNet(**checkpoint["shape"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()