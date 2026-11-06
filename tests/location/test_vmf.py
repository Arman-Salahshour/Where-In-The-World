# In this file LLM was used to design the tests.

import numpy as np

import g07.interfaces as I  # noqa: E741
from g07.location import sphere, vmf

OSLO = (59.9, 10.7)
PARIS = (48.9, 2.3)
TOKYO = (35.7, 139.7)


def test_vmf_samples_are_valid_and_centred():
    rng = np.random.default_rng(0)
    kappa = vmf.kappa_from_km(300.0)
    s = vmf.sample_vmf(OSLO, kappa, 5000, rng)
    I.Prediction("x", samples=s)  # passes the lat/lon checks
    assert sphere.haversine_km(sphere.mean_direction(s), OSLO) < 20
    assert 150 < np.median(sphere.haversine_km(s, np.array(OSLO))) < 500


def test_vmf_spread_shrinks_with_kappa():
    rng = np.random.default_rng(0)
    wide = vmf.sample_vmf(OSLO, 10.0, 2000, rng)
    tight = vmf.sample_vmf(OSLO, 1000.0, 2000, rng)
    d = lambda s: np.median(sphere.haversine_km(s, np.array(OSLO)))  # noqa: E731
    assert d(tight) < d(wide)


def test_kappa_from_km_and_km_from_kappa_are_inverses():
    for km in (50.0, 300.0, 1000.0):
        assert np.isclose(vmf.km_from_kappa(vmf.kappa_from_km(km)), km)
    assert np.allclose(
        vmf.km_from_kappa(np.array([100.0, 400.0])),
        [
            sphere.EARTH_RADIUS_KM / 10.0,
            sphere.EARTH_RADIUS_KM / 20.0,
        ],
    )


def test_vmf_density_integrates_to_one():
    uniform = sphere.sample_uniform(200_000, np.random.default_rng(0))
    for kappa in (1.0, 20.0):
        pdf = np.exp(vmf.vmf_logpdf(uniform, OSLO, kappa))
        assert abs(pdf.mean() * 4 * np.pi - 1.0) < 0.05


def test_vmf_logpdf_peaks_at_the_mean():
    at_mean = vmf.vmf_logpdf(OSLO, OSLO, 50.0)
    elsewhere = vmf.vmf_logpdf(PARIS, OSLO, 50.0)
    assert at_mean > elsewhere


def test_vmf_without_concentration_is_uniform():
    s = vmf.sample_vmf(OSLO, 0.0, 1000, np.random.default_rng(0))
    assert s.shape == (1000, 2)
    assert np.allclose(vmf.vmf_logpdf(s, OSLO, 0.0), -np.log(4 * np.pi))


def test_mixture_samples_and_density():
    rng = np.random.default_rng(0)
    w = np.array([0.7, 0.3])
    mus = np.array([OSLO, TOKYO])
    ks = np.array([200.0, 200.0])
    s = vmf.sample_vmf_mixture(w, mus, ks, 4000, rng)
    near_oslo = (sphere.haversine_km(s, np.array(OSLO)) < 1500).mean()
    assert 0.65 < near_oslo < 0.75
    uniform = sphere.sample_uniform(200_000, rng)
    pdf = np.exp(vmf.vmf_mixture_logpdf(uniform, w, mus, ks))
    assert abs(pdf.mean() * 4 * np.pi - 1.0) < 0.1


def test_mixture_weights_are_normalised():
    w = np.array([0.7, 0.3])
    mus = np.array([OSLO, TOKYO])
    ks = np.array([200.0, 200.0])
    x = np.array([OSLO, PARIS, TOKYO])
    assert np.allclose(
        vmf.vmf_mixture_logpdf(x, 5 * w, mus, ks), vmf.vmf_mixture_logpdf(x, w, mus, ks)
    )
