"""Geometry on the sphere. Everything takes and returns (lat, lon) in degrees.

Used by the baselines, the flow matching model, the metrics and the maps.

    latlon_to_xyz, xyz_to_latlon   convert between degrees and unit vectors
    haversine_km                   great circle distance
    mean_direction                 average location of points on the sphere
    medoid                         the point closest to all the others
    sample_uniform                 points spread uniformly over the sphere
    log_map, exp_map, geodesic     walk on the sphere and back
    tangent_basis                  two directions to walk in at a point

The von Mises-Fisher distribution (the "Gaussian" of the sphere) lives in vmf.py.
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088  # mean radius of the Earth (IUGG)


def latlon_to_xyz(latlon: np.ndarray) -> np.ndarray:
    """(..., 2) degrees -> (..., 3) unit vectors."""
    a = np.radians(np.asarray(latlon, dtype=np.float64))
    lat, lon = a[..., 0], a[..., 1]
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def xyz_to_latlon(xyz: np.ndarray) -> np.ndarray:
    """(..., 3) vectors (any length) -> (..., 2) degrees, lat in [-90, 90], lon in [-180, 180]."""
    v = np.asarray(xyz, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    lat = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return np.stack([lat, lon], axis=-1)


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great circle distance in km between (..., 2) arrays.

    The arrays broadcast, so (N, 1, 2) against (1, M, 2) gives the (N, M) distance matrix.
    """
    a = np.radians(np.asarray(a, dtype=np.float64))
    b = np.radians(np.asarray(b, dtype=np.float64))
    dlat = b[..., 0] - a[..., 0]
    dlon = b[..., 1] - a[..., 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def mean_direction(latlon: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Average of (N, 2) points: mean of their 3D unit vectors, projected back onto the sphere.

    Returns (2,). The result is undefined (NaN) if the vectors cancel out, e.g. two antipodes.
    """
    xyz = latlon_to_xyz(latlon)
    w = np.ones(len(xyz)) if weights is None else np.asarray(weights, dtype=np.float64)
    return xyz_to_latlon((xyz * w[:, None]).sum(axis=0))


def medoid(latlon: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The point of (..., n, 2) with the smallest summed distance to all the others.

    Unlike the mean it is always one of the points, so with points in two far apart groups it
    stays in the larger group. With weights (..., n) the distances to heavier points count more.
    Returns (..., 2), one medoid for every group of n points.
    """
    latlon = np.asarray(latlon, dtype=np.float64)
    distances = haversine_km(latlon[..., :, None, :], latlon[..., None, :, :])  # (..., n, n)
    if weights is not None:
        distances = distances * np.asarray(weights, dtype=np.float64)[..., None, :]
    best = distances.sum(axis=-1).argmin(axis=-1)
    return np.take_along_axis(latlon, best[..., None, None], axis=-2)[..., 0, :]


def sample_uniform(n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """n points (n, 2) in degrees, uniformly distributed over the sphere.

    The height z of a uniform point on the sphere is uniform in [-1, 1] (Archimedes).
    """
    rng = np.random.default_rng() if rng is None else rng
    z = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    ring = np.sqrt(1.0 - z**2)
    return xyz_to_latlon(np.stack([ring * np.cos(phi), ring * np.sin(phi), z], axis=-1))


def _perpendicular(mu: np.ndarray) -> np.ndarray:
    """(..., 3) unit vectors -> (..., 3) unit vectors, each orthogonal to its mu."""
    helper = np.where(np.abs(mu[..., 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    e = np.cross(mu, helper)
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


def tangent_basis(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors (..., 3), orthogonal to the unit vector mu (..., 3) and to each other."""
    mu = np.asarray(mu, dtype=np.float64)
    e1 = _perpendicular(mu)
    return e1, np.cross(mu, e1)


def log_map(mu_latlon: np.ndarray, x_latlon: np.ndarray) -> np.ndarray:
    """Tangent vector at mu that points to x. (..., 3), length = angle in radians.

    Walking this vector from mu along the sphere (exp) ends exactly at x.
    The length is the great circle distance on the unit sphere,
    so multiply by EARTH_RADIUS_KM for km.
    """
    mu = latlon_to_xyz(mu_latlon)
    x = latlon_to_xyz(x_latlon)
    mu, x = np.broadcast_arrays(mu, x)
    cos = np.sum(mu * x, axis=-1, keepdims=True)
    sin = np.linalg.norm(np.cross(mu, x), axis=-1, keepdims=True)
    theta = np.arctan2(sin, cos)
    # x is mu (the vector is 0) or the antipode of mu (every direction is a shortest path)
    tiny = sin < 1e-12
    direction = np.where(tiny, _perpendicular(mu), (x - cos * mu) / np.where(tiny, 1.0, sin))
    return theta * direction


def exp_map(mu_latlon: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Walk along the sphere from mu in the tangent direction v. Returns (..., 2) degrees.

    v is a (..., 3) vector orthogonal to mu, its length is the angle to walk in radians.
    Inverse of log_map.
    """
    mu = latlon_to_xyz(mu_latlon)
    v = np.asarray(v, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    # np.sinc(t / pi) = sin(t) / t, which stays finite at t = 0
    return xyz_to_latlon(np.cos(theta) * mu + np.sinc(theta / np.pi) * v)


def geodesic(a_latlon: np.ndarray, b_latlon: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Point at fraction t of the shortest path from a to b: t=0 is a, t=1 is b. (..., 2) degrees.

    One pair and T fractions: geodesic(a, b, t) with t of shape (T,) gives (T, 2).
    N pairs and T fractions: geodesic(a[:, None], b[:, None], t) gives (N, T, 2).
    """
    t = np.asarray(t, dtype=np.float64)[..., None]
    return exp_map(a_latlon, t * log_map(a_latlon, b_latlon))
