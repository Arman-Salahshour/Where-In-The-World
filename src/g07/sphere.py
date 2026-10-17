"""Geometry on the sphere. Everything takes and returns (lat, lon) in degrees.

Used by the baselines, component A, the metrics and the map.

    latlon_to_xyz, xyz_to_latlon            convert between degrees and unit vectors
    haversine_km                            great circle distance
    mean_direction                          average location of points on the sphere
    sample_vmf, vmf_logpdf                  von Mises-Fisher distribution ("Gaussian" on the sphere)
    sample_vmf_mixture, vmf_mixture_logpdf  mixture of several blobs
    kappa_from_km                           concentration for a given spread in km
    exp_map, log_map, geodesic              walk on the sphere and back

"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088  # here I used the mean radius


def latlon_to_xyz(latlon: np.ndarray) -> np.ndarray:
    """(..., 2) degrees -> (..., 3) unit vectors."""
    a = np.radians(np.asarray(latlon, dtype=np.float64))
    lat, lon = a[..., 0], a[..., 1]
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def xyz_to_latlon(xyz: np.ndarray) -> np.ndarray:
    """(...,3) vectors (any length) -> (..., 2) degrees, lat in [-90, 90], lon in [-180, 180]."""
    v = np.asarray(xyz, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    lat = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return np.stack([lat, lon], axis=-1)


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great circle distance in km between (..., 2) arrays."""
    a = np.radians(np.asarray(a, dtype=np.float64))
    b = np.radians(np.asarray(b, dtype=np.float64))
    dlat = b[..., 0] - a[..., 0]
    dlon = b[..., 1] - a[..., 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def mean_direction(latlon: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Average of (N, 2) points taken in a 3D and projected back to the sphere. Returns (2,)."""
    xyz = latlon_to_xyz(latlon)
    w = np.ones(len(xyz)) if weights is None else np.asarray(weights, dtype=np.float64)
    return xyz_to_latlon((xyz * w[:, None]).sum(axis=0))


def kappa_from_km(sigma_km: float) -> float:
    """Concentration of a vMF whose spread is about sigma_km (small angle approximation)."""
    return 1.0 / (float(sigma_km) / EARTH_RADIUS_KM) ** 2


def _tangent_basis(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to mu and to each other."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(mu[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(mu, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(mu, e1)


def sample_vmf(
    mu_latlon: np.ndarray, kappa: float, n: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """n samples (n, 2) in degrees from a von Mises-Fisher (mean mu_latlon, concentration kappa).

    On the 2-sphere the cosine w to the mean can be drawn in closed form (Wood 1994).
    """
    rng = np.random.default_rng() if rng is None else rng
    mu = latlon_to_xyz(mu_latlon)
    if kappa < 1e-8:  # uniform on the sphere
        w = rng.uniform(-1.0, 1.0, n)
    else:
        u = rng.uniform(0.0, 1.0, n)
        w = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa
    phi = rng.uniform(0.0, 2 * np.pi, n)
    e1, e2 = _tangent_basis(mu)
    ring = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    xyz = w[:, None] * mu + np.sqrt(np.clip(1.0 - w**2, 0.0, 1.0))[:, None] * ring
    return xyz_to_latlon(xyz)


def vmf_logpdf(x_latlon: np.ndarray, mu_latlon: np.ndarray, kappa: float) -> np.ndarray:
    """Log density per unit area of the unit sphere (total area 4 pi) at (..., 2) points."""
    cos = latlon_to_xyz(x_latlon) @ latlon_to_xyz(mu_latlon)
    if kappa < 1e-8:
        return np.full(np.shape(cos), -np.log(4 * np.pi))
    log_c = np.log(kappa) - np.log(2 * np.pi) - kappa - np.log1p(-np.exp(-2.0 * kappa))
    return log_c + kappa * cos


def vmf_mixture_logpdf(
    x_latlon: np.ndarray, weights: np.ndarray, mus_latlon: np.ndarray, kappas: np.ndarray
) -> np.ndarray:
    """Log density of a vMF mixture at (..., 2) points. weights (K,), mus (K, 2), kappas (K,)."""
    weights = np.asarray(weights, dtype=np.float64)
    comp = np.stack(
        [
            np.log(w) + vmf_logpdf(x_latlon, mu, k)
            for w, mu, k in zip(weights, mus_latlon, kappas, strict=True)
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
    """n samples (n, 2) in degrees from a vMF mixture."""
    rng = np.random.default_rng() if rng is None else rng
    weights = np.asarray(weights, dtype=np.float64)
    comp = rng.choice(len(weights), size=n, p=weights / weights.sum())
    out = np.empty((n, 2))
    for k in range(len(weights)):
        idx = np.flatnonzero(comp == k)
        if len(idx):
            out[idx] = sample_vmf(mus_latlon[k], kappas[k], len(idx), rng)
    return out


def _perpendicular(mu: np.ndarray) -> np.ndarray:
    """(..., 3) unti vectors -> (..., 3) unit vectors, eacht orthogonal to its mu."""
    helper = np.where(np.abs(mu[..., 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    e = np.cross(mu, helper)
    return e / np.linalg.norm(e, axis=-1, keepdims=True)

def log_map(mu_latlon: np.ndarray, x_latlon: np.ndarray) -> np.ndarray:
    """Tangent vector at mu that points to x. (..., 3), length = angle in radians.
    
    Walking this vector from mu along the sphere (exp) ends exactly at x.
    The length is the great circle distance on the unit sphere, 
    so multiply by EARTH_RADIUS_KM for km.
    """
    mu = latlon_to_xyz(mu_latlon)
    x = latlon_to_xyz(x_latlon)
    mu, x = np.broadcast_arrays(mu, x)
    cos = np.sum(mu * x, axis = -1, keepdims=True)
    sin = np.linalg.norm(np.cross(mu, x), axis=-1, keepdims=True)
    theta = np.arctan2(sin, cos)
    tiny = sin < 1e-12  # x is mu 
    direction = np.where(tiny, _perpendicular(mu), (x - cos * mu) / np.where(tiny, 1.0, sin))
    return theta * direction

def exp_map(mu_latlon: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Walkt along the sphere from mu in the tangent direction v.
    Returns (..., 2) degrees.
    
    v is a (..., 3) vector orthogonal to mu, its length is the angle to walk in radians.
    Inverse of log_map."""
    mu = latlon_to_xyz(mu_latlon)
    v = np.asarray(v, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    # np.sinc(t/ pi) = sin(t) / t, whichs stays finite at t = 0
    return xyz_to_latlon(np.cos(theta) * mu + np.sinc(theta/np.pi) * v)

def geodesic(a_latlon: np.ndarray, b_latlon: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Point at fraction t of the shortest path from a to b: t=0 is a, t=1 is b. (..., 2) degrees.
    
    t may be an array, then it broadcasts against the points (add trailing axis for a path).
    """
    t = np.asarray(t, dtype=np.float64)[..., None]
    return exp_map(a_latlon, t * log_map(a_latlon, b_latlon))