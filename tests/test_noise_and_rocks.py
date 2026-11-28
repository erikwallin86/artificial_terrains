"""Noise (Basic, Octaves, WeightedSum), rocks and holes: counts, amplitudes, seeds."""
import numpy as np
import pytest

from conftest import heights, run


def test_basic_gives_one_layer_per_scale():
    pipe = run(("Basic", {"scale": [10, 2]}))
    assert len(pipe["terrain_temp"]) == 2
    for terrain in pipe["terrain_temp"]:
        assert np.isfinite(terrain.array).all() and 0.05 < terrain.array.std() < 1.0


def test_octaves_layers_and_weights_without_randomness():
    pipe = run(("Octaves", {"num_octaves": 4, "start": 8, "amplitude_start": 2.0, "persistence": 0.5,
                            "random_amp": 0, "random_sign": False}))
    assert len(pipe["terrain_temp"]) == 4
    np.testing.assert_allclose(pipe["weights"], [2.0, 1.0, 0.5, 0.25])


def test_weighted_sum_is_the_weighted_sum_of_the_layers():
    pipe = run(("Octaves", {"num_octaves": 3, "start": 8, "random_amp": 0, "random_sign": False}))
    layers, weights = [t.array for t in pipe["terrain_temp"]], pipe["weights"]
    array = heights(("Octaves", {"num_octaves": 3, "start": 8, "random_amp": 0, "random_sign": False}),
                    ("WeightedSum", {}))
    np.testing.assert_allclose(array, sum(w * layer for w, layer in zip(weights, layers)))


def test_a_seed_is_reproducible_and_another_seed_differs():
    recipe = [("Octaves", {"num_octaves": 4, "start": 8}), ("WeightedSum", {}), ("Rocks", {}), ("Combine", {})]
    first, again, other = heights(*recipe, seed=5), heights(*recipe, seed=5), heights(*recipe, seed=6)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_rocks_are_non_negative_and_at_most_their_height():
    pipe = run(("Rocks", {"rock_size": [1.0], "rock_heights": [0.3]}))
    array = pipe["terrain_temp"][0].array
    assert array.min() >= 0 and array.max() <= 0.3 + 1e-9 and array.max() > 0.1


def test_a_higher_fraction_gives_fewer_rocks():
    cover = [np.mean(run(("Rocks", {"rock_size": [1.0], "fraction": fraction}))["terrain_temp"][0].array > 0)
             for fraction in (0.6, 0.8, 0.9)]
    assert cover[0] > cover[1] > cover[2] > 0


def test_holes_are_non_positive():
    array = run(("Holes", {"size_list": [1.0]}))["terrain_temp"][0].array
    assert array.max() <= 0 and array.min() < -0.05
    assert array.min() >= -0.25 - 1e-9  # a quarter of the size by default
