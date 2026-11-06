"""The von Mises-Fisher (vMF) distribution on the sphere: the "Gaussian" of the sphere.

A vMF has a centre mu and a concentration kappa. Its density is proportional to
exp(kappa * cos(angle to mu)), so a large kappa gives a tight blob and kappa = 0 is uniform.
Everything takes and returns (lat, lon) in degrees, the geometry comes from sphere.py.

    kappa_from_km, km_from_kappa           convert between a spread in km and kappa
    sample_vmf, vmf_logpdf                 one blob
    sample_vmf_mixture, vmf_mixture_logpdf several blobs with weights
"""

from __future__ import annotations

import numpy as np

from g07.location import sphere


def kappa_from_km(sigma_km: float) -> float:
    """Concentration kappa of a vMF with a spread of sigma_km.

    Near its centre a vMF looks like a flat 2D Gaussian with variance 1 / kappa (on the unit
    sphere) per axis, so sigma_km is the standard deviation per axis. The mean distance to the
    centre is about 1.25 times larger. The approximation is good up to a few hundred km.
    """
    return 1.0 / (float(sigma_km) / sphere.EARTH_RADIUS_KM) ** 2


def km_from_kappa(kappa: np.ndarray | float) -> np.ndarray | float:
    """Inverse of kappa_from_km: the spread in km (standard deviation per axis)."""
    return sphere.EARTH_RADIUS_KM / np.sqrt(kappa)


def sample_vmf(
    mu_latlon: np.ndarray, kappa: float, n: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """n samples (n, 2) in degrees from a vMF with
    one centre mu_latlon (2,) and concentration kappa.

    On the 2-sphere the cosine w to the centre can be drawn in closed form (Wood 1994).
    """
    rng = np.random.default_rng() if rng is None else rng
    if kappa < 1e-8:
        return sphere.sample_uniform(n, rng)
    mu = sphere.latlon_to_xyz(mu_latlon)
    u = rng.uniform(0.0, 1.0, n)
    w = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa
    phi = rng.uniform(0.0, 2 * np.pi, n)
    e1, e2 = sphere.tangent_basis(mu)
    ring = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    xyz = w[:, None] * mu + np.sqrt(np.clip(1.0 - w**2, 0.0, 1.0))[:, None] * ring
    return sphere.xyz_to_latlon(xyz)


def vmf_logpdf(x_latlon: np.ndarray, mu_latlon: np.ndarray, kappa: float) -> np.ndarray:
    """Log density at (..., 2) points x, for one centre mu_latlon (2,).

    The density is per unit area of the unit sphere (total area 4 pi), so a uniform
    distribution has log density -log(4 pi) = -2.531.
    """
    cos = sphere.latlon_to_xyz(x_latlon) @ sphere.latlon_to_xyz(mu_latlon)
    if kappa < 1e-8:
        return np.full(np.shape(cos), -np.log(4 * np.pi))
    log_c = np.log(kappa) - np.log(2 * np.pi) - kappa - np.log1p(-np.exp(-2.0 * kappa))
    return log_c + kappa * cos


def vmf_mixture_logpdf(
    x_latlon: np.ndarray, weights: np.ndarray, mus_latlon: np.ndarray, kappas: np.ndarray
) -> np.ndarray:
    """Log density of a vMF mixture at (..., 2) points. weights (K,), mus (K, 2), kappas (K,).

    The weights are normalised to sum to 1, the same as in sample_vmf_mixture.
    """
    weights = np.asarray(weights, dtype=np.float64)
    log_w = np.log(weights / weights.sum())
    comp = np.stack(
        [
            lw + vmf_logpdf(x_latlon, mu, k)
            for lw, mu, k in zip(log_w, mus_latlon, kappas, strict=True)
        ],
        axis=0,
    )
    m = comp.max(axis=0)
    return m + np.log(np.exp(comp - m).sum(axis=0))


def sample_vmf_mixture(
    weights: np.ndarray,
    mus_latlon: np.ndarray,
    kappas: np.ndarray,
    n: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """n samples (n, 2) in degrees from a vMF mixture. The weights are normalised to sum to 1."""
    rng = np.random.default_rng() if rng is None else rng
    weights = np.asarray(weights, dtype=np.float64)
    comp = rng.choice(len(weights), size=n, p=weights / weights.sum())
    out = np.empty((n, 2))
    for k in range(len(weights)):
        idx = np.flatnonzero(comp == k)
        if len(idx):
            out[idx] = sample_vmf(mus_latlon[k], kappas[k], len(idx), rng)
    return out
