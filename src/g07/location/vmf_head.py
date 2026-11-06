"""Component A, first probalisitv version: an MLP that outputs a vMF mixture.

emedding (512) -> MLP -> K weights, K centres on the sphere, K concentration kappa

The three parts of the output are turned into valid mixture parameters like this
    weights     softmax over K numbers, so they are positive and sum to 1
    centres     a 3D vector per component, scaled to length 1, so it is a point on the sphere
    kappas      exp of a number, between KAPPA_MIN and KAPPA_MAX on a log scale
                (a sigmoid of the network output)

Training minimises the negative log likelihood (NLL) of the true location under the mixture,
the same quantity the evalutaion reports. 'VMFPredcitor' follows the shared Predictor contract.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from g07 import interfaces as I  # noqa: E741
from g07.location import sphere, vmf
from g07.location.networks import Mlp

KAPPA_MIN = 1.0  # a very wide bump
KAPPA_MAX = 1.0e4  # a narrow bump, stops the head from collapsing onto a single images


class VmfHead(nn.Module):
    """MLP from an embedding to the parameters of a K component vMF mixture."""

    def __init__(self, input_dim: int, k: int = 5):
        super().__init__()
        self.k = k
        self.net = Mlp(input_dim, 5 * k)  # k logits, 3k centre numbers, k log kappas

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns log weights (N, K), centres as unit vectors (N, K, 3) and kappas (N, K)."""
        out = self.net(x)
        k = self.k
        log_w = torch.log_softmax(out[:, :k], dim=1)
        mu = F.normalize(out[:, k : 4 * k].reshape(-1, k, 3), dim=-1)
        lo, hi = math.log(KAPPA_MIN), math.log(KAPPA_MAX)
        kappa = (lo + (hi - lo) * torch.sigmoid(out[:, 4 * k :])).exp()
        return log_w, mu, kappa


def mixture_nll(
    log_w: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor, target_xyz: torch.Tensor
) -> torch.Tensor:
    """Mean NLL in nats per steradian of ture unit vectors (N, 3) under the mixtures."""
    log_c = torch.log(kappa) - math.log(2 * math.pi) - kappa - torch.log(-torch.expm1(-2 * kappa))
    cos = (mu * target_xyz[:, None, :]).sum(-1)
    return -torch.logsumexp(log_w + log_c + kappa * cos, dim=1).mean()


@torch.no_grad()
def _val_nll(head: VmfHead, inputs: np.ndarray, targets_xyz: torch.Tensor) -> float:
    head.eval()
    x = torch.as_tensor(inputs, dtype=torch.float32)
    value = mixture_nll(*head(x), targets_xyz).item()
    head.train()
    return value


def fit_vmf_head(
    inputs: np.ndarray,
    latlon: np.ndarray,
    k: int = 5,
    epochs: int = 100,
    lr: float = 0.005,
    batch_size: int = 256,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 0,
    verbose: bool = False,
) -> VmfHead:
    """Train on (embeddings, true (lat, lon)). With `val`the weights of the best val NLL epoch
    are restored, and patience > 0 stops after that many epochs without improvement.
    The choosen epoch is stored in head.train_info."""
    head = VmfHead(inputs.shape[1], k)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    features = torch.as_tensor(inputs, dtype=torch.float32)
    targets = torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32)
    val_targets = None
    if val is not None:
        val_targets = torch.as_tensor(sphere.latlon_to_xyz(val[1]), dtype=torch.float32)
    n = len(features)
    step = batch_size if 0 < batch_size < n else n

    head.train()
    best, best_state, best_epoch, waited = float("inf"), None, epochs - 1, 0
    for epoch in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, step):
            idx = order[start : start + step]
            optimizer.zero_grad()
            mixture_nll(*head(features[idx]), targets[idx]).backward()
            optimizer.step()

        stop = False
        if val is not None:
            score = _val_nll(head, val[0], val_targets)
            if score < best:
                best, best_epoch, waited = score, epoch, 0
                best_state = copy.deepcopy(head.state_dict())
            else:
                waited += 1
                stop = patience > 0 and waited >= patience
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1 or stop):
            train_nll = _val_nll(head, inputs, targets)
            extra = f"  val NLL {score:.3f}" if val is not None else ""
            print(f"  epoch {epoch + 1:4d}/{epochs}  train NLL {train_nll:.3f}{extra}")
        if stop:
            break

    if best_state is not None:
        head.load_state_dict(best_state)
        if verbose:
            print(f"  restored best epoch {best_epoch + 1} (val NLL {best:.3f})")
    head.train_info = {"epochs_run": epoch + 1, "best_epoch": best_epoch + 1}
    return head.eval()


class VmfPredictor:
    """Shared Predictor contract: Returns the density (mixture), samples from it and a point."""

    name = "vmf_mixture"

    def __init__(self, head: VmfHead, n_samples: int = 100, seed: int = 0):
        self.head = head.cpu().eval()
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[I.Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        log_w, mu, kappa = self.head(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        weights = log_w.exp().numpy().astype(np.float64)
        weights /= weights.sum(axis=1, keepdims=True)
        centres = sphere.xyz_to_latlon(mu.numpy().astype(np.float64))  # (N, K, 2)
        kappas = kappa.numpy().astype(np.float64)

        preds = []
        for i, image_id in enumerate(image_ids):
            w, c, kap = weights[i], centres[i], kappas[i]
            samples = vmf.sample_vmf_mixture(w, c, kap, self.n_samples, self.rng)
            # best guess: the component centre where the mixture density is highest
            point = tuple(c[int(np.argmax(vmf.vmf_mixture_logpdf(c, w, c, kap)))])
            preds.append(
                I.Prediction(
                    image_id, point=point, samples=samples, mixture=I.VmfMixture(w, c, kap)
                )
            )
        return preds


def fit_from_embeddings(
    train: I.EmbeddingSet,
    val: I.EmbeddingSet | None = None,
    k: int = 5,
    epochs: int = 100,
    lr: float = 0.005,
    batch_size: int = 256,
    early_stopping: bool = False,
    patience: int = 0,
    verbose: bool = False,
) -> VmfHead:
    """Train the head on the rows of an EmbeddingSet that have coordinates.
    With early_stopping the val rows decide which epoch is kept."""

    def labelled(data: I.EmbeddingSet) -> tuple[np.ndarray, np.ndarray]:
        ok = np.flatnonzero(np.isfinite(data.lat) & np.isfinite(data.lon))
        return data.embeddings[ok], np.column_stack((data.lat[ok], data.lon[ok]))

    inputs, latlon = labelled(train)
    val_xy = labelled(val) if early_stopping and val is not None else None
    if val_xy is not None and len(val_xy[0]) == 0:
        val_xy = None
    return fit_vmf_head(
        inputs, latlon, k, epochs, lr, batch_size, val=val_xy, patience=patience, verbose=verbose
    )
