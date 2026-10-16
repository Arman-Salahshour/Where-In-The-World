import numpy as np
from matplotlib.figure import Figure

import g07.interfaces as I
from g07.maps import plot_prediction_map, sample_density


def test_density_peaks_at_the_samples():
    samples = np.array([[59.9, 10.7], [60.4, 5.3]])  # Oslo, Bergen
    lat, lon, density = sample_density(samples, kappa_km=300, step=1.0)
    assert density.shape == (len(lat), len(lon))
    assert np.isfinite(density).all() and (density >= 0).all()
    peak_lat, peak_lon = np.unravel_index(density.argmax(), density.shape)
    assert abs(lat[peak_lat] - 60) <= 2 and 4 <= lon[peak_lon] <= 12


def test_prediction_map_draws(tmp_path):
    pred = I.Prediction("img", point=(48.8, 2.3), samples=[[48.8, 2.3], [45.7, 4.8]])
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    plot_prediction_map(ax, pred, true_latlon=(50.8, 4.4), background=np.array([[0.0, 0.0]]))
    fig.savefig(tmp_path / "map.png")
    assert (tmp_path / "map.png").stat().st_size > 0
