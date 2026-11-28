# Changelog

## 0.21.0

- **Breaking:** one convention for all shapes: `yaw_deg` counterclockwise from +x (at 0 a
  plane or step varies along x), `aspect` > 1 stretches along yaw; `Plane` passes
  through `position`. Seeded terrains are now reproducible (and so differ from 0.20.1).
- Added the session (`at.session`), `AGENTS.md` and ~100 pytest tests.
- Fixed `Terrain.resolution` on non-square grids, `ToPrimary` piling up terrains, and
  smaller bugs.
