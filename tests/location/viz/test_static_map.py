# In this file LLM was used to design the tests.

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g07.location.viz import style
from g07.location.viz.static_map import (
    density_grid,
    plot_contours,
    plot_density,
    plot_hills,
    plot_markers,
    plot_paths,
    plot_points,
    plot_prediction_map,
    world_grid,
)


def cloud(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([59.9 + rng.normal(0, 2, n), 10.7 + rng.normal(0, 3, n)])


def drawn(ax):
    """The collections of the map itself, without the land layer."""
    return [c for c in ax.collections if c.get_gid() != "land"]


def test_land_is_drawn_once_even_if_the_axes_are_prepared_twice():
    fig, ax = plt.subplots()
    style.world_axes(ax)
    style.world_axes(ax)
    assert len(ax.collections) == 1
    assert len(style.land_rings()) > 100
    plt.close(fig)


def test_density_integrates_to_one_and_peaks_at_the_samples():
    lats, lons, density = density_grid(cloud(), kappa_km=300.0)
    cell = np.radians(1.0) ** 2 * np.cos(np.radians(lats))[:, None]
    assert abs((density * cell).sum() - 1) < 0.03
    i, j = np.unravel_index(density.argmax(), density.shape)
    assert abs(lats[i] - 59.9) < 3 and abs(lons[j] - 10.7) < 4


def test_prediction_map_draws_density_and_markers():
    fig, ax = plt.subplots()
    prediction = SimpleNamespace(samples=cloud(), point=None)
    background = np.array([[48.0, 2.0], [40.0, -3.0]])
    plot_prediction_map(ax, prediction, (59.4, 10.4), background)
    assert len(ax.images) == 1
    assert len(drawn(ax)) == 3  # background, best guess, true location
    plt.close(fig)


def test_prediction_map_needs_a_point_or_samples():
    fig, ax = plt.subplots()
    try:
        plot_prediction_map(ax, SimpleNamespace(samples=None, point=None))
    except ValueError:
        pass
    else:
        raise AssertionError("expected a ValueError")
    plt.close(fig)


def test_plot_points_draws_a_seeded_subset():
    fig, ax = plt.subplots()
    plot_points(ax, np.linspace(-80, 80, 1000), np.linspace(-170, 170, 1000), max_points=100)
    assert len(drawn(ax)[0].get_offsets()) == 100
    plt.close(fig)


def test_paths_are_cut_at_the_dateline():
    fig, ax = plt.subplots()
    path = np.array([[10.0, 170.0], [12.0, 178.0], [14.0, -176.0], [16.0, -170.0]])
    plot_paths(ax, path[None], arrows_at=())
    segments = drawn(ax)[0].get_segments()
    assert len(segments) == 2  # one piece east of the dateline, one west of it
    plt.close(fig)


def test_density_layer_and_zoom_keep_the_view():
    fig, ax = plt.subplots()
    style.world_axes(ax, region=(-100, -40, -60, 15))
    lats, lons, density = density_grid(cloud(), kappa_km=300.0)
    plot_density(ax, lats, lons, density)
    assert ax.get_xlim() == (-100, -40) and ax.get_ylim() == (-60, 15)
    plt.close(fig)


def test_markers_do_not_repeat_legend_entries():
    fig, ax = plt.subplots()
    plot_markers(ax, (1.0, 2.0), (3.0, 4.0))
    plot_markers(ax, (1.0, 2.0), (3.0, 4.0))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["best guess", "true location"]
    plt.close(fig)


def test_world_grid_and_contours_keep_the_world_view():
    lats, lons, cells = world_grid()
    assert cells.shape == (len(lats), len(lons), 2)
    fig, ax = plt.subplots()
    plot_contours(ax, lats, lons, cells[..., 0], levels=[0.0, 45.0])
    assert ax.get_xlim() == (-180, 180)
    plt.close(fig)


def test_hills_are_lifted_north_by_their_height():
    lats, lons, density = density_grid(cloud(), kappa_km=300.0)

    def top_of_highest_layer(lift):
        fig, ax = plt.subplots()
        plot_hills(ax, lats, lons, density, lift=lift)
        top = max(path.vertices[:, 1].max() for path in drawn(ax)[-2].get_paths())
        plt.close(fig)
        return top

    assert top_of_highest_layer(16) - top_of_highest_layer(0) > 10
