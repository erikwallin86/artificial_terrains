"""Reproducibility, repeated runs and grid geometry (fixes in 0.20.2)."""
import math
import unittest

import numpy as np

import artificial_terrains as at

GRID = [("Seed", 3), ("Size", [40, 20]), ("GridSize", [200, 100])]
ROUGH = [("Octaves", {"num_octaves": 6, "start": 16, "amplitude_start": 0.25}), ("WeightedSum", {}),
         ("Rocks", {"rock_size": [0.5, 1.0], "rock_heights": [0.15, 0.3]}), ("Combine", {}), ("Combine", {})]


def terrain(entries):
    at.run(GRID + entries)
    return at.get_terrain()


class FixesTest(unittest.TestCase):
    def test_same_seed_gives_the_same_terrain(self):
        # Octaves' random weights used NumPy's global generator, not the seed
        first, second = terrain(ROUGH).array, terrain(ROUGH).array
        np.testing.assert_array_equal(first, second)

    def test_seeded_random_restores_the_global_generator(self):
        np.random.seed(7)
        expected = np.random.random(3)
        np.random.seed(7)
        terrain([("Random", 5), ("Gaussian", {}), ("Combine", {})])
        np.testing.assert_array_equal(np.random.random(3), expected)

    def test_to_primary_does_not_pile_up_across_runs(self):
        # Mutable default lists kept terrains from earlier runs
        for _ in range(3):
            at.run(GRID + [("Plane", {}), ("ToPrimary", {})])
            self.assertEqual(len(at.get_terrains()), 1)

    def test_resolution_and_slope_on_a_non_square_grid(self):
        plane = terrain([("Plane", {"pitch_deg": 5})])  # rises along +x (yaw 0)
        self.assertEqual(plane.resolution, (0.2, 0.2))
        at.run(GRID + [("Plane", {"pitch_deg": 5}), ("Slope", {})])
        self.assertAlmostEqual(at._last_pipe["slope_deg"][0], 5.0, places=2)

    def test_size_accepts_a_tuple_and_a_string(self):
        for size in ((40, 20), "40x20"):
            at.run([("Size", size), ("GridSize", [40, 20]), ("Plane", {})])
            self.assertEqual(at.get_terrain().array.shape, (40, 20))
            self.assertEqual(list(at.get_terrain().extent), [-20, 20, -10, 10])


if __name__ == "__main__":
    unittest.main()
