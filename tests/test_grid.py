"""The grid: size, resolution or grid size, extent, location and axis order."""
import numpy as np
import pytest

import artificial_terrains as at
from conftest import heights, run


def test_size_and_grid_size_give_shape_and_centred_extent():
    run(("Plane", {}))
    terrain = at.get_terrain()
    assert terrain.array.shape == (100, 50)  # indexed [x, y]
    assert list(terrain.extent) == [-10, 10, -5, 5]
    assert terrain.resolution == pytest.approx((0.2, 0.2))


def test_resolution_is_points_per_metre():
    at.run([("Size", [20, 10]), ("Resolution", 4), ("Plane", {})])
    assert at.get_terrain().array.shape == (80, 40)


def test_the_last_of_resolution_and_grid_size_wins():
    at.run([("Size", [20, 10]), ("Resolution", 4), ("GridSize", [10, 5]), ("Plane", {})])
    assert at.get_terrain().array.shape == (10, 5)
    at.run([("Size", [20, 10]), ("GridSize", [10, 5]), ("Resolution", 4), ("Plane", {})])
    assert at.get_terrain().array.shape == (80, 40)


def test_location_moves_the_extent():
    run(("Location", [100, -50]), ("Plane", {}))
    assert list(at.get_terrain().extent) == [90, 110, -55, -45]


def test_axis_0_is_x():
    # A plane rising along +x changes along axis 0 only
    array = heights(("Plane", {"pitch_deg": 10}))
    assert np.all(np.diff(array, axis=0) > 0)
    np.testing.assert_allclose(np.diff(array, axis=1), 0, atol=1e-12)
