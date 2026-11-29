"""Plots: shaded relief, contours, the gallery (their properties, not pictures)."""
import glob

import numpy as np

import artificial_terrains as at
from artificial_terrains.utils.plots import add_contours, hillshade, new_fig, plot_gallery

from conftest import run


def plane(pitch_deg, yaw_deg=0):
    run(("Plane", {"pitch_deg": pitch_deg, "yaw_deg": yaw_deg}))
    return at.get_terrain()


def test_hillshade_depends_on_orientation_only():
    flat = hillshade(plane(0))
    assert flat.shape == plane(0).array.shape
    assert np.allclose(flat, np.sin(np.radians(45)))  # flat: sin(altitude)
    # Light from the north-west (azimuth 315): ground rising to the south-east faces it
    facing = hillshade(plane(10, yaw_deg=-45)).mean()
    away = hillshade(plane(10, yaw_deg=135)).mean()  # rises to the north-west
    assert facing > away + 0.1
    assert np.ptp(hillshade(plane(10, yaw_deg=135))) < 1e-6  # uniform on a plane
    # Raising every height leaves the shading unchanged
    terrain = plane(10)
    raised = at.utils.terrains.Terrain.from_array(terrain.array + 5.0, size=terrain.size)
    assert np.allclose(hillshade(raised), hillshade(terrain))


def test_contour_levels_cover_the_heights_at_the_interval():
    terrain = plane(10)  # 20 m along x: heights within +-tan(10 deg) * 10 m = +-1.76 m
    fig, ax = new_fig()
    levels = add_contours(ax, terrain, 0.5)
    assert np.allclose(np.diff(levels), 0.5)
    assert levels[0] <= terrain.array.min() and levels[-1] >= terrain.array.max()
    assert np.allclose(levels[[0, -1]], [-2.0, 2.0])


def test_plot_with_relief_and_contours_writes_a_file():
    run(("Plane", {"pitch_deg": 5}), ("Plot", {"relief": True, "contour": 0.5}))
    assert len(glob.glob("**/Plot/*.png", recursive=True)) == 1


def test_gallery_has_a_panel_per_terrain():
    terrains = [plane(p) for p in (0, 5, 10)]
    fig = plot_gallery(terrains, columns=2, titles=["a", "b", "c"], contour=1.0)
    titled = [ax for ax in fig.axes if ax.get_title()]
    assert len(fig.axes) == 4 and len(titled) == 3
    run(("Gaussian", None), ("Gaussian", {"position": [5, 0]}), ("PlotGallery", {"columns": 2}))
    assert len(glob.glob("**/PlotGallery/gallery.png", recursive=True)) == 1
