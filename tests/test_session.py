"""The session interface: methods with explicit arguments, the same terrain as at.run."""
import inspect
import unittest
from pathlib import Path

import numpy as np

import artificial_terrains as at
from artificial_terrains import terrain_session as session_module

GRID = dict(size=[40, 20], grid_size=[200, 100], seed=3)


def rough(t):
    return (t.octaves(num_octaves=6, start=16, amplitude_start=0.25).weighted_sum()
            .rocks(rock_size=[0.5, 1.0], rock_heights=[0.15, 0.3]).combine().combine())


class SessionTest(unittest.TestCase):
    def test_same_terrain_as_the_entries_through_at_run(self):
        t = rough(at.session(**GRID)).plane(pitch_deg=5).to_primary().combine()
        at.run(t.entries)
        np.testing.assert_array_equal(t.terrain.array, at.get_terrain().array)
        self.assertEqual(t.recipe[0], ("Octaves", {"num_octaves": 6, "start": 16, "amplitude_start": 0.25}))
        self.assertEqual(t.grid, [("Seed", 3), ("Size", [40, 20]), ("GridSize", [200, 100])])

    def test_rough_ground_on_a_slope(self):
        ground = rough(at.session(**GRID)).terrain.array
        plane = at.session(**GRID).plane(pitch_deg=5).terrain.array
        both = rough(at.session(**GRID)).plane(pitch_deg=5).to_primary().combine().terrain.array
        np.testing.assert_allclose(both, ground + plane)
        self.assertAlmostEqual(at.session(**GRID).plane(pitch_deg=5).slope().pipe["slope_deg"][0], 5.0)

    def test_arguments_are_explicit_and_checked(self):
        parameters = inspect.signature(at.Session.octaves).parameters
        self.assertEqual(parameters["start"].default, 128)
        self.assertIn("pitch_deg", inspect.signature(at.Session.plane).parameters)
        with self.assertRaises(TypeError):
            at.session().octaves(octaves=3)
        with self.assertRaises(KeyError):
            at.session().config("NoSuchCfg")

    def test_the_stub_is_up_to_date(self):
        stub = Path(session_module.__file__).with_suffix(".pyi")
        self.assertEqual(stub.read_text(), session_module.stub_text(),
                         "regenerate with: python -c 'import artificial_terrains.terrain_session as s; s.write_stub()'")


if __name__ == "__main__":
    unittest.main()
