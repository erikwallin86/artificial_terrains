"""The shapes, against their formulas (utils/artificial_shapes.py), on the small grid."""
import math

import numpy as np
import pytest

import artificial_terrains as at
from conftest import heights, run, x_y

X, Y = x_y()


def test_yaw_is_counterclockwise_from_x_for_every_directional_shape():
    tan = math.tan(math.radians(5))
    np.testing.assert_allclose(heights(("Plane", {"pitch_deg": 5})), X * tan, atol=1e-12)
    np.testing.assert_allclose(heights(("Plane", {"pitch_deg": 5, "yaw_deg": 90})), Y * tan, atol=1e-12)
    np.testing.assert_allclose(heights(("Plane", {"pitch_deg": 5, "yaw_deg": 180})), -X * tan, atol=1e-12)
    step = heights(("Step", {"height": 1.0, "yaw_deg": 90}))  # the row on the edge (y = 0) is rounding
    np.testing.assert_array_equal(step[Y != 0], 1.0 * (Y[Y != 0] > 0))
    np.testing.assert_allclose(heights(("Sine", {"height": 2.0, "width": 5.0, "yaw_deg": 90})),
                               np.sin(2 * np.pi * Y / 5.0), atol=1e-12)


def test_plane_passes_through_its_position():
    array = heights(("Plane", {"pitch_deg": 5, "position": [4, 2]}))
    np.testing.assert_allclose(array, (X - 4) * math.tan(math.radians(5)), atol=1e-12)


def test_gaussian_peak_and_widths():
    # height * exp(-x^2 / (2 r_x^2)) * exp(-y^2 / (2 r_y^2)), r_x = width sqrt(aspect) / 2, r_y = width / (2 sqrt(aspect))
    expected = 2.0 * np.exp(-0.5 * ((X - 2) / 4.0) ** 2) * np.exp(-0.5 * ((Y + 1) / 1.0) ** 2)
    array = heights(("Gaussian", {"position": [2, -1], "height": 2.0, "width": 4.0, "aspect": 4.0}))
    np.testing.assert_allclose(array, expected, atol=1e-12)


def test_step_and_smooth_step_rise_along_x_at_yaw_0():
    np.testing.assert_array_equal(heights(("Step", {"position": [1, 0], "height": 0.5})), 0.5 * (X > 1))
    array = heights(("SmoothStep", {"position": [1, 0], "height": 0.5}))  # the ramp is as long as it is high
    assert np.all(array[X <= 1] == 0) and np.all(array[X >= 1.5] == 0.5)
    np.testing.assert_allclose(array[np.isclose(X, 1.2)], 0.5 * (3 * 0.4**2 - 2 * 0.4**3))


def test_cube_and_sphere():
    cube = heights(("Cube", {"position": [0, 0], "height": 0.3, "width": 2.0}))
    np.testing.assert_array_equal(cube, 0.3 * ((abs(X) < 1) & (abs(Y) < 1)))
    sphere = heights(("Sphere", {"position": [0, 0], "height": 1.0, "width": 4.0}))
    assert sphere.max() == pytest.approx(1.0) and np.all(sphere[np.hypot(X, Y) > 2] == 0)


def test_sine_along_x():
    array = heights(("Sine", {"height": 0.4, "width": 5.0}))  # peak to peak, wavelength
    np.testing.assert_allclose(array, 0.2 * np.sin(2 * np.pi * X / 5.0), atol=1e-12)


@pytest.mark.parametrize("shape", ["Gaussian", "Sphere", "Cube", "Donut"])
def test_aspect_above_one_stretches_along_the_yaw_direction(shape):
    # The footprint (above 5 % of the peak) is longer along the yaw direction: x at 0, y at 90
    def length(array, axis):  # metres covered along an axis (0.2 m spacing)
        return 0.2 * np.any(array > 0.05 * array.max(), axis=1 - axis).sum()
    for yaw, along in ((0, 0), (90, 1)):
        array = heights((shape, {"height": 1.0, "width": 4.0, "aspect": 2.0, "yaw_deg": yaw}))
        assert length(array, along) > 1.3 * length(array, 1 - along), (shape, yaw)


def test_a_list_of_features_gives_one_terrain_each():
    pipe = run(("Gaussian", {"position": [[-3, 0], [3, 0]], "height": [1.0, 2.0]}))
    assert len(pipe["terrain_temp"]) == 2
    assert [t.array.max() for t in pipe["terrain_temp"]] == pytest.approx([1.0, 2.0], abs=0.01)


def test_features_are_reset_after_a_shape():
    # The next shape does not inherit the first one's height
    pipe = run(("Gaussian", {"height": 3.0}), ("Gaussian", {}), ("Combine", "Max"))
    assert at.get_terrain().array.max() == pytest.approx(3.0, abs=0.01)
    assert pipe["height"] == []
