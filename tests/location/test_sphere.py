# In this file LLM was used to design the tests.

import numpy as np

from g07.location import sphere

OSLO = (59.9, 10.7)
PARIS = (48.9, 2.3)

PAIRS = [
    (OSLO, PARIS),
    ((90.0, 0.0), OSLO),
    ((-90.0, 0.0), (90.0, 0.0)),
    ((0.0, 179.0), (0.0, -179.0)),
]


def test_xyz_round_trip():
    pts = np.array([[59.9, 10.7], [-33.9, 151.2], [0.0, -180.0], [89.0, 20.0]])
    back = sphere.xyz_to_latlon(sphere.latlon_to_xyz(pts))
    assert np.allclose(back[:3, 0], pts[:3, 0])
    assert np.allclose(np.abs(back[:, 1]), np.abs(pts[:, 1]))  # +-180 are the same meridian


def test_haversine_known_values():
    d = sphere.haversine_km(OSLO, PARIS)
    assert 1300 < d < 1400
    assert sphere.haversine_km(OSLO, OSLO) == 0.0
    assert np.isclose(sphere.haversine_km((0, 0), (0, 180)), np.pi * sphere.EARTH_RADIUS_KM)
    # wrap around the date line is short
    assert sphere.haversine_km((0, 179.5), (0, -179.5)) < 120


def test_mean_direction_handles_date_line():
    m = sphere.mean_direction(np.array([[0.0, 179.0], [0.0, -179.0]]))
    assert abs(abs(m[1]) - 180.0) < 1e-6


def test_sample_uniform_covers_the_sphere():
    pts = sphere.sample_uniform(100_000, np.random.default_rng(0))
    assert pts.shape == (100_000, 2)
    assert np.all(np.abs(pts[:, 0]) <= 90) and np.all(np.abs(pts[:, 1]) <= 180)
    z = sphere.latlon_to_xyz(pts)[:, 2]
    assert abs(z.mean()) < 0.02  # as many points north as south
    assert abs(z.var() - 1 / 3) < 0.01  # the height of a uniform point is uniform in [-1, 1]


def test_tangent_basis_is_orthonormal():
    mu = sphere.latlon_to_xyz(np.array([OSLO, (90.0, 0.0), (0.0, 179.0), (-33.9, 151.2)]))
    e1, e2 = sphere.tangent_basis(mu)
    for a, b in [(e1, mu), (e2, mu), (e1, e2)]:
        assert np.allclose((a * b).sum(axis=-1), 0.0)
    assert np.allclose(np.linalg.norm(e1, axis=-1), 1.0)
    assert np.allclose(np.linalg.norm(e2, axis=-1), 1.0)


def test_exp_and_log_are_inverses():
    for a, b in PAIRS:
        v = sphere.log_map(a, b)
        assert sphere.haversine_km(sphere.exp_map(a, v), b) < 1e-6
        assert np.allclose(sphere.log_map(a, sphere.exp_map(a, v)), v, atol=1e-9)


def test_log_length_is_the_haversine_distance():
    for a, b in PAIRS:
        km = np.linalg.norm(sphere.log_map(a, b)) * sphere.EARTH_RADIUS_KM
        assert np.isclose(km, sphere.haversine_km(a, b), atol=1e-6)


def test_log_map_of_the_same_point_is_zero_and_of_the_antipode_has_length_pi():
    assert np.allclose(sphere.log_map(OSLO, OSLO), 0.0)
    antipode = (-OSLO[0], OSLO[1] - 180.0)
    assert np.isclose(np.linalg.norm(sphere.log_map(OSLO, antipode)), np.pi)


def test_geodesic_endpoints_and_midpoint():
    for a, b in PAIRS:
        d = sphere.haversine_km(a, b)
        mid = sphere.geodesic(a, b, 0.5)
        assert sphere.haversine_km(sphere.geodesic(a, b, 0.0), a) < 1e-6
        assert sphere.haversine_km(sphere.geodesic(a, b, 1.0), b) < 1e-6
        assert np.isclose(sphere.haversine_km(a, mid), d / 2, atol=1e-6)
        assert np.isclose(sphere.haversine_km(mid, b), d / 2, atol=1e-6)
    assert sphere.haversine_km(sphere.geodesic((0, 179), (0, -179), 0.5), (0, 180)) < 1e-6


def test_geodesic_shapes_for_one_pair_and_for_many_pairs():
    t = np.linspace(0.0, 1.0, 5)
    assert sphere.geodesic(OSLO, PARIS, t).shape == (5, 2)
    a = np.array([OSLO, PARIS, (0.0, 0.0)])
    b = np.array([PARIS, (0.0, 0.0), OSLO])
    path = sphere.geodesic(a[:, None], b[:, None], t)
    assert path.shape == (3, 5, 2)
    assert np.allclose(path[:, 0], a)
    assert np.allclose(sphere.haversine_km(path[:, -1], b), 0, atol=1e-6)
