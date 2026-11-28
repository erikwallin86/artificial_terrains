# Developing artificial_terrains

For changing the library. How to use it: `README.md` and `AGENTS.md`.

## Tests

```
uv run --extra test pytest
```

About 100 tests in a few seconds, each in its own temporary directory
(`tests/conftest.py`: `run(...)` and `heights(...)` on a 20 x 10 m, 0.2 m grid). They test
small parts exactly, so that recipes built from them work: `test_grid` (size,
resolution, axes), `test_shapes` (each shape against its formula),
`test_noise_and_rocks`, `test_combine_and_modify` (which list, operations, `last`,
modifiers), `test_measure_random_loops`, `test_fixes`, `test_session`, and
`test_configs` (every ready-made config runs and gives a finite terrain;
`uv run python -m artificial_terrains.utils.examples` still plots them for looking).
A new module or behaviour gets a test of its property (a height, a slope, a count),
not a picture. `RuntimeWarning`s fail.

## Looking at the terrains

From the repository root (uses its current state):

```
uv run python -m artificial_terrains.utils.examples
```

Plots every ready-made config (about 60, `utils/examples.py`) to `example_plots/` in
about half a minute. The tests check that they run and give finite terrains; the plots
are for seeing that they look right, e.g. after changing a shape or a module (compare
with the plots from before the change).

Rendered in Blender too (to `example_renders/`, as well as the plots), with the uv
environment's packages (the same Python version as Blender; README: Blender with uv):

```
PYTHONPATH=$PWD:$(uv run python -c "import site; print(site.getsitepackages()[0])") \
  blender --background --python-use-system-env --python artificial_terrains/utils/examples.py
```

It renders every config in turn (most within two minutes) and skips renders that
already exist, so a second run only does the missing ones (delete `example_renders/` to
redo them).

## The session's methods and stub

`terrain_session.py` builds one `Session` method per module at import, from the
module's signature and docstring, so a new module needs no extra code there. The
editor stub `terrain_session.pyi` is generated; after adding a module or changing its
arguments, regenerate it (`test_session` fails until then):

```
uv run python -c "import artificial_terrains.terrain_session as s; s.write_stub()"
```

## Releasing

Set the version in `pyproject.toml` and add a few lines to `CHANGELOG.md` (breaking
changes first; details belong in the commits).
