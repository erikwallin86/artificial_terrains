# Changelog

## 0.22.0

- Shaded relief and contours: `Plot(relief=True, contour=...)`, `utils.plots.hillshade`
  (not rescaled per terrain, so shading compares between terrains), `add_contours`
  (fixed interval, every fifth thicker); `PlotGallery` and `plot_gallery` for many
  terrains in one figure.

## 0.21.0

- **Breaking:** one convention for all shapes: `yaw_deg` counterclockwise from +x (at 0 a
  plane or step varies along x), `aspect` > 1 stretches along yaw; `Plane` passes
  through `position`. Seeded terrains are now reproducible (and so differ from 0.20.1).
- Added the session (`at.session`), `AGENTS.md` and ~100 pytest tests.
- Fixed `Terrain.resolution` on non-square grids, `ToPrimary` piling up terrains, and
  smaller bugs.
