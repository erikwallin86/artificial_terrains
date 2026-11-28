"""Measures (Slope, SetSlope, Roughness), random features, and loops."""
import numpy as np
import pytest

import artificial_terrains as at
from conftest import run


@pytest.mark.parametrize("pitch_deg, yaw_deg", [(0, 0), (5, 90), (12, 30)])
def test_slope_of_a_plane_is_its_pitch(pitch_deg, yaw_deg):
    pipe = run(("Plane", {"pitch_deg": pitch_deg, "yaw_deg": yaw_deg}), ("Slope", {}))
    assert pipe["slope_deg"][0] == pytest.approx(pitch_deg, abs=1e-6)


def test_set_slope_gives_the_target_mean_slope():
    octaves = ("Octaves", {"num_octaves": 5, "start": 8, "random_amp": 0, "random_sign": False})
    pipe = run(octaves, ("Slope", {}), ("SetSlope", 10), ("WeightedSum", {}), ("Slope", {}))
    assert pipe["slope_deg"][-1] == pytest.approx(10, abs=0.01)


def test_roughness_is_one_for_flat_ground_and_more_for_rocks():
    flat = run(("Plane", {}), ("Roughness", {"sigma_meter": 1}))["roughness"][0]
    rocks = run(("Rocks", {"rock_size": [1.0], "rock_heights": [0.3]}), ("Roughness", {"sigma_meter": 1}))["roughness"][0]
    assert flat == pytest.approx(1.0) and rocks > flat


def test_random_draws_features_for_the_next_shape():
    pipe = run(("Random", 5), ("Gaussian", {}))
    peaks = [terrain.array.max() for terrain in pipe["terrain_temp"]]
    assert len(peaks) == 5 and all(0.5 < peak <= 5.0 for peak in peaks)  # heights uniform in [1, 5] m


def test_random_is_reproducible_with_a_seed():
    draw = lambda seed: [t.array for t in run(("Random", 4), ("Gaussian", {}), seed=seed)["terrain_temp"]]
    np.testing.assert_array_equal(draw(2), draw(2))
    assert not np.allclose(draw(2)[0], draw(3)[0])


def test_loop_runs_the_rest_n_times_and_end_loop_collects():
    pipe = run(("Loop", 3), ("Plane", {}), ("EndLoop", {}))
    assert len(pipe["terrain_temp"]) == 3


def test_tiles_stack_back_into_the_whole_extent():
    at.run([("Size", [20, 10]), ("Resolution", 5), ("Loop", "2x1"), ("Gaussian", {}), ("EndLoop", {}), ("Stack", {})])
    terrain = at.get_terrain()
    assert terrain.array.shape == (100, 50) and list(terrain.extent) == [-10, 10, -5, 5]
