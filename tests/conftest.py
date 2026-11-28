"""Shared helpers: run a recipe on a small grid in a temporary directory."""
import numpy as np
import pytest

import artificial_terrains as at

SIZE = [20, 10]  # metres
GRID = [100, 50]  # points: 0.2 m spacing


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    """Modules with output folders create them in the working directory."""
    monkeypatch.chdir(tmp_path)


def run(*entries, seed=1, size=SIZE, grid=GRID):
    """Run ``entries`` on the small grid; return the final pipe."""
    at.run([("Seed", seed), ("Size", list(size)), ("GridSize", list(grid)), *entries])
    return dict(at._last_pipe)


def heights(*entries, **grid):
    """Run ``entries`` and return the resulting terrain's array."""
    run(*entries, **grid)
    return at.get_terrain().array


def x_y(size=SIZE, grid=GRID):
    """The sample coordinates, as the library places them (no endpoint, from the extent's start)."""
    x = -size[0] / 2 + np.arange(grid[0]) * size[0] / grid[0]
    y = -size[1] / 2 + np.arange(grid[1]) * size[1] / grid[1]
    return np.meshgrid(x, y, indexing="ij")
