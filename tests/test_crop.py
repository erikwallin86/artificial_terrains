"""Crop: a part of a terrain in its own coordinates, on the pipe's grid, centred."""
import numpy as np

import artificial_terrains as at
from artificial_terrains.utils.terrains import Terrain
from conftest import run


def test_crop_of_a_plane_keeps_its_heights_and_centres_it():
    # A plane z = 0.1 x + 0.2 y on a map grid far from the origin (as a GeoTIFF's)
    dx = 0.5
    x = 1000.0 + np.arange(200) * dx
    y = 5000.0 + np.arange(100) * dx
    array = 0.1 * x[:, None] + 0.2 * y[None, :]
    plane = Terrain.from_array(array, extent=[1000.0, 1100.0, 5000.0, 5050.0])
    pipe = run(("Crop", {"extent": [1020.0, 1040.0, 5010.0, 5020.0], "terrain_temp": [plane]}))
    terrain = at.get_terrain()
    assert terrain.array.shape == (100, 50)  # the pipe's grid (conftest: 100 x 50 over 20 x 10 m)
    np.testing.assert_allclose(terrain.extent, [-10, 10, -5, 5])
    np.testing.assert_allclose(pipe["crop_centre"], [1030.0, 5015.0])
    xs = 1020.0 + np.arange(100) * 0.2
    ys = 5010.0 + np.arange(50) * 0.2
    np.testing.assert_allclose(terrain.array, 0.1 * xs[:, None] + 0.2 * ys[None, :], atol=1e-9)


def test_crop_with_endpoints_spans_the_whole_extent():
    x = np.arange(400) * 0.25
    plane = Terrain.from_array(np.repeat(x[:, None], 40, axis=1), extent=[0.0, 100.0, 0.0, 10.0])
    run(("Crop", {"extent": [10.0, 30.0, 0.0, 5.0], "endpoint": True, "terrain_temp": [plane]}))
    row = at.get_terrain().array[:, 0]
    np.testing.assert_allclose([row[0], row[-1]], [10.0, 30.0], atol=1e-9)


def test_modules_after_a_crop_generate_on_its_grid_and_combine():
    dx = 0.5
    x = 1000.0 + np.arange(200) * dx
    flat = Terrain.from_array(np.zeros((200, 100)), extent=[1000.0, 1100.0, 5000.0, 5050.0])
    pipe = run(("Crop", {"extent": [1020.0, 1050.0, 5010.0, 5020.0], "grid_size": None, "terrain_temp": [flat]}),
               ("Plane", {"pitch_deg": 45}), ("Combine", "Add"))
    assert pipe["size"] == [30.0, 10.0] and pipe["grid_size"] == [60, 20]
    np.testing.assert_allclose(pipe["extent"], [-15, 15, -5, 5])
    terrain = at.get_terrain()
    assert terrain.array.shape == (60, 20)
    np.testing.assert_allclose(terrain.array[-1, 0] - terrain.array[0, 0], 59 * 0.5, atol=1e-9)  # tan 45 = 1


def test_crop_without_set_grid_keeps_the_pipe_grid():
    flat = Terrain.from_array(np.zeros((200, 100)), extent=[1000.0, 1100.0, 5000.0, 5050.0])
    pipe = run(("Crop", {"extent": [1020.0, 1050.0, 5010.0, 5020.0], "set_grid": False, "terrain_temp": [flat]}))
    assert pipe["size"] == [20, 10] and pipe["grid_size"] == [100, 50]  # conftest's
