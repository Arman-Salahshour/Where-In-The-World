import numpy as np

import g07.interfaces as I  # noqa: E741
import g07.models.placeholder_a as placeholder_a
import g07.sphere as sphere

# In this file LLM was used to design the tests.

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


def test_vmf_samples_are_valid_and_centred():
    rng = np.random.default_rng(0)
    kappa = sphere.kappa_from_km(300.0)
    s = sphere.sample_vmf(OSLO, kappa, 5000, rng)
    I.Prediction("x", samples=s)  # passes the lat/lon checks
    assert sphere.haversine_km(sphere.mean_direction(s), OSLO) < 20
    assert 150 < np.median(sphere.haversine_km(s, np.array(OSLO))) < 500


def test_vmf_spread_shrinks_with_kappa():
    rng = np.random.default_rng(0)
    wide = sphere.sample_vmf(OSLO, 10.0, 2000, rng)
    tight = sphere.sample_vmf(OSLO, 1000.0, 2000, rng)
    d = lambda s: np.median(sphere.haversine_km(s, np.array(OSLO)))  # noqa: E731
    assert d(tight) < d(wide)


def test_vmf_density_integrates_to_one():
    rng = np.random.default_rng(0)
    uniform = sphere.sample_vmf((0, 0), 0.0, 200_000, rng)  # uniform points on the sphere
    for kappa in (1.0, 20.0):
        pdf = np.exp(sphere.vmf_logpdf(uniform, OSLO, kappa))
        assert abs(pdf.mean() * 4 * np.pi - 1.0) < 0.05


def test_vmf_logpdf_peaks_at_the_mean():
    at_mean = sphere.vmf_logpdf(OSLO, OSLO, 50.0)
    elsewhere = sphere.vmf_logpdf(PARIS, OSLO, 50.0)
    assert at_mean > elsewhere


def test_mixture_samples_and_density():
    rng = np.random.default_rng(0)
    w = np.array([0.7, 0.3])
    mus = np.array([OSLO, [35.7, 139.7]])
    ks = np.array([200.0, 200.0])
    s = sphere.sample_vmf_mixture(w, mus, ks, 4000, rng)
    near_oslo = (sphere.haversine_km(s, np.array(OSLO)) < 1500).mean()
    assert 0.65 < near_oslo < 0.75
    uniform = sphere.sample_vmf((0, 0), 0.0, 200_000, rng)
    pdf = np.exp(sphere.vmf_mixture_logpdf(uniform, w, mus, ks))
    assert abs(pdf.mean() * 4 * np.pi - 1.0) < 0.1


def _clustered_embeddings():
    rng = np.random.default_rng(0)
    centres = {"NO": (59.9, 10.7, 0), "JP": (35.7, 139.7, 1)}
    ids, emb, lat, lon, cty = [], [], [], [], []
    for country, (la, lo, axis) in centres.items():
        for i in range(30):
            e = rng.normal(scale=0.1, size=8)
            e[axis] += 3.0
            ids.append(f"{country}{i}")
            emb.append(e)
            lat.append(la + rng.normal(scale=0.5))
            lon.append(lo + rng.normal(scale=0.5))
            cty.append(country)
    return I.EmbeddingSet(ids, np.array(emb), lat, lon, cty, ["train"] * len(ids))


def test_placeholder_predicts_the_right_cluster():
    train = _clustered_embeddings()
    model = placeholder_a.KnnPlaceholder(train, k=10)
    q = np.zeros((2, 8))
    q[0, 0] = 1.0  # looks like the Norwegian cluster
    q[1, 1] = 1.0  # looks like the Japanese cluster
    preds = model.predict(q, ["a", "b"])
    assert sphere.haversine_km(preds[0].point, OSLO) < 100
    assert preds[0].country_probs == {"NO": 1.0}
    assert preds[1].country_probs == {"JP": 1.0}
    assert preds[0].samples.shape == (10, 2)


def test_exp_and_log_are_inverses():
    for a, b in PAIRS:
        v = sphere.log_map(a, b)
        assert sphere.haversine_km(sphere.exp_map(a, v), b) < 1e-6
        assert np.allclose(sphere.log_map(a, sphere.exp_map(a, v)), v, atol=1e-9)


def test_log_length_is_the_haversine_distance():
    for a, b in PAIRS:
        km = np.linalg.norm(sphere.log_map(a, b)) * sphere.EARTH_RADIUS_KM
        assert np.isclose(km, sphere.haversine_km(a, b), atol=1e-6)


def test_geodesic_endpoints_and_midpoint():
    for a, b in PAIRS:
        d = sphere.haversine_km(a, b)
        mid = sphere.geodesic(a, b, 0.5)
        assert sphere.haversine_km(sphere.geodesic(a, b, 0.0), a) < 1e-6
        assert sphere.haversine_km(sphere.geodesic(a, b, 1.0), b) < 1e-6
        assert np.isclose(sphere.haversine_km(a, mid), d / 2, atol=1e-6)
        assert np.isclose(sphere.haversine_km(mid, b), d / 2, atol=1e-6)
    assert sphere.haversine_km(sphere.geodesic((0, 179), (0, -179), 0.5), (0, 180)) < 1e-6
