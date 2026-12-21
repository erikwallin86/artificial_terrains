# Using artificial_terrains (for agents and new users)

How the library works, which modules to use for what, recipes that are checked
against the code, and the pitfalls. The design is described in the paper
(arXiv 2506.19751); this file is about the Python API as of 0.22.0 (CHANGELOG.md lists the changes).

## Use the session

```python
import artificial_terrains as at

t = at.session(size=[40, 20], grid_size=[200, 100], seed=3)   # metres; points
t.octaves(num_octaves=6, start=16, amplitude_start=0.25).weighted_sum()
t.rocks(rock_size=[0.5, 1.0], rock_heights=[0.15, 0.3]).combine().combine()
t.plane(pitch_deg=5).to_primary().combine()
t.terrain.array    # runs the recipe: heights in metres, indexed [x, y]
t.recipe           # the entries without the grid (AGXCave adds its own grid and seed)
```

Every module is a method (snake case: `WeightedSum` -> `weighted_sum`; `Terrain` ->
`from_array`) with the module's own arguments, keyword only, with its defaults; a typo is
an error. A module's `default` argument is the first positional one (`t.combine("Max")`).
Calls chain and only record; `t.terrain` (or `t.run()`) runs the whole recipe with
`at.run`, so loops work as anywhere; `t.pipe` is the final pipe (e.g. `slope_deg` after
`t.slope()`). Ready-made configs: `t.config("RocksCfg", rock_density=0.5)`. Editors
complete the methods from `terrain_session.pyi` (regenerate after module changes:
`python -c "import artificial_terrains.terrain_session as s; s.write_stub()"`).
`help(at.Session.octaves)` shows a module's arguments and docstring.

The rest of this file explains what the methods do; `at.run(entries)` with
`(name, options)` pairs is the same underneath.

## The model in five lines

1. A terrain is made by an **ordered list of modules**: `at.run([(name, options), ...])`.
2. Every module gets the **pipe** (a dict) plus its own options (options override the
   pipe), and merges what it returns into the pipe. Nothing is ever removed from it.
3. Terrains live in two lists in the pipe: generators append to **`terrain_temp`**;
   combiners (`Combine`, `WeightedSum`) reduce `terrain_temp` and append the result to
   **`terrain_prim`**. A combiner or modifier uses `terrain_temp` if it is non-empty,
   otherwise `terrain_prim` (`last=N`: only the last N).
4. `at.get_terrain()` returns the last of `terrain_prim` (else of `terrain_temp`): a
   `Terrain` with `.array` (metres, indexed `[x, y]`), `.extent`, `.size`.
5. `at.run` returns `None`; the final pipe is kept globally (not reentrant).

Entries are `(name, options)` pairs. Options: a dict (keyword arguments), `None`, or
any other value as the module's `default` argument (its meaning differs per module).
Plain strings and the CLI's `"Name:arg"` form do not work in `at.run`.

## The grid

Start with `('Size', [X, Y])` (metres, a list: a tuple crashes) and either
`('Resolution', r)` (points per metre) or `('GridSize', [nx, ny])`; the last one wins.
The extent is centred on the origin (`('Location', [x, y])` moves it). Defaults: 50 m,
2 points per metre. Axes: `array[i, j]` is x, y.

## Modules by job

| Job | Modules (defaults) |
|---|---|
| Grid, seed | `Size(50)`, `Extent([-25,25,-25,25])`, `Location`, `Resolution(5)`, `GridSize(100)`, `Seed(int \| 'persistent_random')` |
| Smooth ground (noise) | `Basic(scale=[400,32,0.5] m)`: one layer per length scale, about +-0.5 each. `Octaves(num_octaves=10, start=128 m, persistence=0.6, amplitude_start=10, random_amp=0.5, random_sign=True)`: scales halve from `start`, writes layers and `weights`; then `WeightedSum` |
| Rocks, holes | `Rocks(rock_size=[0.5,1,2,4] m, rock_heights=size/2, fraction=0.8, random_shift=False)`; higher `fraction`: fewer, narrower rocks. `Holes(size_list, heights=size/4, fraction)`: negative |
| Shapes | `Plane`, `Gaussian`, `SmoothStep`, `Step`, `Donut`, `Sphere`, `Cube`, `Sine`, `Crater`, `Function('expr of x, y, r')`; features `position`, `height`, `width`, `aspect`, `yaw_deg`, `pitch_deg` (lists give one terrain each). One convention for all: `yaw_deg` is the shape's direction, counterclockwise from +x (at 0 a plane, step or sine varies along x); `aspect` is length along that direction over length across (> 1 stretches along it) |
| Random features | `Random(n)` draws positions, heights, widths... for the next shape; `SetDistribution('height=uniform(0,2)')`; `AsProbability`, `AsLookupFor('width')` |
| Combine | `Combine('Add' \| 'Max' \| 'Min' \| 'Prod', last=None)`, `WeightedSum`, `ToPrimary` (temp to prim), `Compose('Over'...)`, `Stack` (after loops) |
| Modify (in place) | `Scale(factor)`, `Add(term)`, `Negate`, `Absolute`, `Clip`, `Smooth(sigma_meter=5)`, `BezierRemap`, `Resample`, `Crop(extent)` (a part in the terrain's own coordinates, e.g. a GeoTIFF's map grid from `LoadTIF(center_in_origin=False)`, on the pipe's grid, centred; `crop_centre` in the pipe), `AsFactor` (turns a terrain into a `factor` field) |
| Measure, set | `Slope` (mean slope, needed before `SetSlope`), `SetSlope(target_slope_deg)`, `Roughness(sigma_meter=5)`, `SetRoughness`, `SurfaceStructure`, `FindRocks` |
| Files, plots | `Save`, `Load`, `LoadTIF`, `Terrain(from_array)`, `Plot` (`relief=True`: grayscale shaded relief, the same brightness for the same slope on every terrain; `contour=1.0`: height contours every metre), `PlotGallery` (many terrains in one figure, e.g. after `Load`), `SaveData`, `LogData`; functions `utils.plots.plot_terrain`, `plot_gallery`, `hillshade`, `add_contours` |
| Loops | `Loop(n \| 'AxB' \| 'param=linspace(a,b,n)')` ... `EndLoop` (then `Stack` for tiles) |
| Ready-made configs | 53 names (`at.configs.get_cfg_names()`), usable as entries: e.g. `('RocksCfg', {'rock_density': 0.5})`, `('GROUND_FROM_NOISE', None)`, `('ROCKS', None)`. Config objects can also be added: `cfg + cfg`, `cfg + [entries]` |

## Recipes (checked)

On `t = at.session(size=[40, 20], grid_size=[200, 100], seed=s)` (tests/test_session.py):

| Terrain | Session calls |
|---|---|
| Flat | `t.plane()` |
| 5 degrees uphill along +x | `t.plane(pitch_deg=5)` (`yaw_deg` turns it counterclockwise: 90 rises along +y; through height 0 at `position`, default the centre) |
| Rough forest-like ground (about -0.2..+0.35 m) | `t.octaves(num_octaves=6, start=16, amplitude_start=0.25).weighted_sum().rocks(rock_size=[0.5, 1.0], rock_heights=[0.15, 0.3]).combine().combine()`: the first `combine` merges the rock layers (temp), the second adds them onto the ground (prim) |
| Rough ground on a 5 degree slope | the rough ground, then `.plane(pitch_deg=5).to_primary().combine()`: `to_primary` moves the plane to prim, where the ground is, so `combine` adds both (without it, `combine` only sees the plane) |
| A roughness dial d (0 smooth .. 1 rough) | the rough ground, then `.scale(d)`; or `amplitude_start` and `rock_heights` times d |

As entries for `at.run`: `ROUGH = [('Octaves', {'num_octaves': 6, 'start': 16,
'amplitude_start': 0.25}), ('WeightedSum', {}), ('Rocks', {'rock_size': [0.5, 1.0],
'rock_heights': [0.15, 0.3]}), ('Combine', {}), ('Combine', {})]`, prefixed with
`('Seed', s), ('Size', [X, Y]), ('GridSize', [nx, ny])`.

`SetSlope` does not tilt: it rescales the octave weights so the mean slope has the
target magnitude, in a random direction (and changes roughness). For a slope in a given
direction, add a `Plane`.

## Pitfalls

- **Equal length scales give identical noise**: every noise layer uses the pipe's seed,
  so e.g. an octave at 1 m and `Basic` at 1 m are the same field.
- **Implicit pipe values**: `factor` (from `AsFactor`, `Set`, `AndSetDifficulty`) changes
  every later `Scale`; feature keys from `Random` go to the next shape; `weights` from
  `Octaves` go to `WeightedSum`.
- `LoadOrGenerateAndSetSlopeCfg` and `COMBINED_*` read and write `./Terrains/octaves`
  relative to the working directory; modules with `create_folder` make folders.
- With default `Octaves` a 40 m patch has metres of relief (std about 0.9 m): scale
  `amplitude_start` down for machine-scale terrain.
- **Tiles with `GridSize`**: `Loop('2x1')` gives every tile the whole grid size, so after
  `Stack` the resolution is doubled (`SPLIT_AND_STACK` halves it by hand); with
  `Resolution` (points per metre) it is consistent.
- **`Roughness` near the edges**: the smoothing flattens a tilted plane's edges, so a plane
  measures slightly above 1 (1.003 for 10 degrees, sigma 1 m), about as much as small rocks.

Fixed in 0.21.0 (tests/test_fixes.py; CHANGELOG.md): a seed now makes `Octaves` reproducible (it has
its own generator; NumPy's global one is untouched) and seeded `Random` restores
NumPy's global state; `ToPrimary` no longer piles up terrains across runs;
`Terrain.resolution` is the spacing per array axis, so `Slope`, `SetSlope`, `Smooth` and
`Roughness` are right on non-square grids; `SetSlope`'s failure path; `Size` accepts
tuples and `'AxB'`.

## Tests and changes

`DEVELOPERS.md`: the tests (`uv run --extra test pytest`, ~100, a few seconds), what a
new module's test checks, regenerating the session stub, releasing.

## In AGXCave

A session's `recipe` is what AGXCave takes, e.g. real-to-sim's
`rigid_ground(t.recipe, size=...)`; AGXCave prepends its own seed and grid.

`HeightfieldGeneratorCfg(recipe=...)` runs
`at.run([('Seed', ...), ('Size', size), ('GridSize', vertices)] + recipe.modules)` and
uses `at.get_terrain()`. `CombinedHeightfieldRecipeCfg(children=[...])` takes lists of
entries or anything with `.modules` (library config objects work); a bare string such as
`"ROCKS"` does not, but `[('ROCKS', None)]` does. AGXCave has its own copies of a few
configs that differ from the library's: its `AngledPlaneCfg` randomises pitch and yaw,
its `AndSetDifficulty` is just `Scale`.
