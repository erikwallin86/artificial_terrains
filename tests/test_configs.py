"""Every ready-made config runs on a small grid and gives a finite terrain of the right shape.

This replaces the "do all outputs work" part of running ``utils/examples.py`` (which
plots them; keep that for looking at them).
"""
import numpy as np
import pytest

import artificial_terrains as at

NEEDS_FILES = {"LOAD", "SAVE", "GROUND_FROM_NOISE_LOAD", "GROUND_FROM_NOISE_SAVE",
               "LoadFromSeveralAndSetSlopeCfg", "LoadOrGenerateAndSetSlopeCfg"}
"""Read or write terrain files (tested elsewhere, not here)."""
NEEDS_A_TERRAIN = {"AndSetDifficulty", "AndFlatInCenterCfg"}
"""Modify a terrain already built: run after a plane."""
OWN_GRID = {"CRATER", "SPLIT_AND_STACK", "TerrainAndHillsAndPerimiterCfg"}
"""Set their own extent, resolution or grid size."""
# The COMBINED_* configs write ./Terrains/octaves: inside each test's temporary directory.


@pytest.mark.parametrize("name", sorted(set(at.configs.get_cfg_names()) - NEEDS_FILES))
def test_config_runs(name):
    before = [("Plane", {}), ("ToPrimary", {})] if name in NEEDS_A_TERRAIN else []
    at.run([("Seed", 1), ("Size", [20, 20]), ("GridSize", [40, 40]), *before, (name, None)])
    terrain = at.get_terrain()
    assert terrain is not None, f"{name} gave no terrain"
    assert terrain.array.ndim == 2 and np.isfinite(terrain.array).all()
    if name not in OWN_GRID:
        assert terrain.array.shape == (40, 40)
