import numpy as np

from g07.location.viz import globe


def test_the_centre_is_in_the_middle_and_the_far_side_is_hidden():
    centre = (59.9, 10.7)
    xy, visible = globe.project(np.array([centre, [-59.9, -169.3]]), centre)
    assert np.allclose(xy[0], 0, atol=1e-9) and visible.tolist() == [True, False]


def test_a_point_90_degrees_away_is_on_the_rim():
    xy, _ = globe.project(np.array([[0.0, 90.0]]), (0.0, 0.0))
    assert np.allclose(xy, [[1.0, 0.0]])