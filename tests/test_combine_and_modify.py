"""Combining (which list, operations, last=N) and modifiers, on known terrains."""
import numpy as np
import pytest

import artificial_terrains as at
from conftest import heights, run, x_y

X, Y = x_y()
PLANE = ("Plane", {"pitch_deg": 10})  # tan(10 deg) * x
STEP = ("Step", {"height": 1.0})  # 1 where x > 0
P, S = X * np.tan(np.radians(10)), 1.0 * (X > 0)


@pytest.mark.parametrize("operation, expected", [
    ("Add", P + S), ("Max", np.maximum(P, S)), ("Min", np.minimum(P, S)), ("Prod", P * S)])
def test_combine_operations(operation, expected):
    np.testing.assert_allclose(heights(PLANE, STEP, ("Combine", operation)), expected, atol=1e-12)


def test_combine_moves_the_result_from_temp_to_prim():
    pipe = run(PLANE, STEP, ("Combine", {}))
    assert pipe["terrain_temp"] == [] and len(pipe["terrain_prim"]) == 1


def test_combine_uses_temp_if_not_empty_else_prim():
    # The second Combine only sees the new step (temp), so prim holds two terrains
    pipe = run(PLANE, ("Combine", {}), STEP, ("Combine", {}))
    assert len(pipe["terrain_prim"]) == 2
    np.testing.assert_allclose(at.get_terrain().array, S, atol=1e-12)
    # With ToPrimary the step joins the plane in prim, and Combine adds both
    np.testing.assert_allclose(heights(PLANE, ("Combine", {}), STEP, ("ToPrimary", {}), ("Combine", {})), P + S,
                               atol=1e-12)


def test_combine_last_n():
    pipe = run(PLANE, STEP, STEP, ("Combine", {"operation": "Add", "last": 2}))
    assert len(pipe["terrain_temp"]) == 1
    np.testing.assert_allclose(pipe["terrain_prim"][-1].array, 2 * S, atol=1e-12)


@pytest.mark.parametrize("modifier, expected", [
    (("Scale", 3.0), 3 * P), (("Add", {"term": 0.5}), P + 0.5), (("Negate", {}), -P), (("Absolute", {}), abs(P)),
    (("Clip", {"clip_min": -0.5, "clip_max": 0.5}), np.clip(P, -0.5, 0.5))])
def test_modifiers(modifier, expected):
    np.testing.assert_allclose(heights(PLANE, modifier), expected, atol=1e-12)


def test_smooth_keeps_the_mean_and_lowers_the_spread():
    recipe = [("Rocks", {"rock_size": [1.0], "rock_heights": [0.3]})]
    rough, smooth = heights(*recipe), heights(*recipe, ("Smooth", {"sigma_meter": 0.5}))
    assert smooth.std() < 0.7 * rough.std()
    assert smooth.mean() == pytest.approx(rough.mean(), abs=0.01)
