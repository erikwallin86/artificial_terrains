"""A session-style interface: every module is a method with explicit arguments.

    import artificial_terrains as at

    t = at.session(size=[40, 20], grid_size=[200, 100], seed=3)
    t.octaves(num_octaves=6, start=16, amplitude_start=0.25).weighted_sum()
    t.rocks(rock_size=[0.5, 1.0], rock_heights=[0.15, 0.3]).combine().combine()
    t.plane(pitch_deg=5).to_primary().combine()   # 5 degrees uphill along +x
    terrain = t.terrain   # runs the recipe; a Terrain with .array, .extent, .size
    t.recipe              # the entries without the grid, e.g. for AGXCave

A method records the module with its arguments and returns the session, so calls
chain; nothing runs until ``terrain`` (or ``run()``) is asked for, then the whole
recipe runs with ``at.run`` (so loops work as in any recipe). Method names are the
module names in snake case (``WeightedSum`` -> ``weighted_sum``; ``Terrain`` -> ``from_array``);
the arguments are the
module's own, keyword only, with its defaults. Pipe values (the terrain lists, the
grid) are not arguments: the session holds the grid, and the terrain lists flow from
module to module as in ``at.run``. A module's ``default`` argument (whose meaning
differs between modules) is given as the first positional argument when needed:
``t.combine("Max")``. Ready-made configs: ``t.config("RocksCfg", rock_density=0.5)``.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

PIPE_ARGUMENTS = {"self", "terrain_temp", "terrain_prim", "call_number", "call_total", "size", "extent",
                  "resolution", "grid_size", "default", "kwargs", "_", "args", "logger", "info_dict"}
"""Module arguments that come from the pipe or the session, not from the caller."""


METHOD_NAMES = {"Terrain": "from_array"}
"""Module methods named otherwise (``terrain`` is the session's result)."""


def method_name(name: str) -> str:
    """The session method of a module."""
    return METHOD_NAMES.get(name, snake_case(name))


def snake_case(name: str) -> str:
    """``WeightedSum`` -> ``weighted_sum``, ``LoadTIF`` -> ``load_tif``."""
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def module_classes() -> dict[str, type]:
    """The modules defined in the library's module files (not the configs)."""
    from .configs import get_cfg_names
    from .modules.modules import MODULES

    configs = set(get_cfg_names())
    return {name: cls for name, cls in MODULES.items() if name not in configs}


SHAPE_FEATURES = ("position", "height", "width", "aspect", "yaw_deg", "pitch_deg")
"""What the shape modules (``Generative`` and its subclasses) take through ``**kwargs``; one
value, or a list for one shape each. ``None``: the pipe's (e.g. from ``random``) or the
shape's default."""


def module_parameters(cls: type) -> list[inspect.Parameter]:
    """The caller's arguments of a module: its ``__call__`` parameters, keyword only.

    The shapes (subclasses of ``Generative``) forward everything to ``Generative``, so they
    get its parameters (but ``function_name``, which the subclass sets) and the features.
    """
    from .modules.generating_function import Generative

    function = inspect.unwrap(cls.__call__)
    extra = []
    if issubclass(cls, Generative):
        if cls is not Generative:
            function = inspect.unwrap(Generative.__call__)
        extra = [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None) for name in SHAPE_FEATURES]
    parameters = []
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name in PIPE_ARGUMENTS or parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
            continue
        if cls is not Generative and parameter.name == "function_name" and issubclass(cls, Generative):
            continue
        parameters.append(parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY))
    return parameters + extra


class Session:
    """Build a terrain recipe module by module (see the module docstring)."""

    def __init__(self, size: float | list[float] = 50, resolution: float | None = None,
                 grid_size: int | list[int] | None = None, seed: int | None = None):
        if resolution is not None and grid_size is not None:
            raise ValueError("Give resolution or grid_size, not both")
        self.grid: list[tuple[str, Any]] = []
        if seed is not None:
            self.grid.append(("Seed", seed))
        self.grid.append(("Size", list(size) if isinstance(size, (list, tuple)) else size))
        if grid_size is not None:
            self.grid.append(("GridSize", list(grid_size) if isinstance(grid_size, (list, tuple)) else grid_size))
        else:
            self.grid.append(("Resolution", 5 if resolution is None else resolution))
        self.recipe: list[tuple[str, Any]] = []
        """The entries added so far, without the grid (``(name, options)``, as ``at.run`` takes)."""
        self._terrain = None
        self._pipe: dict | None = None

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc) -> None:
        return None

    def add_module(self, name: str, default: Any = None, **options: Any) -> Session:
        """Add any module or config by name (what the generated methods do)."""
        if default is not None:
            options = {"default": default, **options}
        self.recipe.append((name, options))
        self._terrain = None
        return self

    def config(self, name: str, **options: Any) -> Session:
        """Add a ready-made config (``at.configs.get_cfg_names()``), e.g. ``config("RocksCfg", rock_density=0.5)``."""
        from .configs import get_cfg_names

        if name not in get_cfg_names():
            raise KeyError(f"No config {name!r}; see at.configs.get_cfg_names()")
        return self.add_module(name, **options)

    @property
    def entries(self) -> list[tuple[str, Any]]:
        """The grid and the recipe: what ``at.run`` gets."""
        return self.grid + self.recipe

    def run(self) -> Session:
        """Run the recipe (``terrain`` does this when needed)."""
        import artificial_terrains as at

        at.run(self.entries)
        self._pipe = dict(at._last_pipe)
        self._terrain = at.get_terrain()
        return self

    @property
    def terrain(self):
        """The resulting terrain (runs the recipe if it changed): ``.array`` (metres, ``[x, y]``), ``.extent``."""
        if self._terrain is None:
            self.run()
        return self._terrain

    @property
    def pipe(self) -> dict:
        """The final pipe of the last run (e.g. ``slope_deg`` after ``slope()``)."""
        if self._terrain is None:
            self.run()
        return self._pipe


def _make_method(name: str, cls: type):
    parameters = module_parameters(cls)
    names = {parameter.name for parameter in parameters}

    def method(self, default=None, **options):
        unknown = set(options) - names
        if unknown:
            raise TypeError(f"{method_name(name)}() got unexpected arguments {sorted(unknown)}; "
                            f"its arguments: {sorted(names)}")
        return self.add_module(name, default, **options)

    self_parameter = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    default_parameter = inspect.Parameter("default", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None)
    method.__signature__ = inspect.Signature([self_parameter, default_parameter, *parameters])
    method.__name__ = method_name(name)
    method.__qualname__ = f"Session.{method.__name__}"
    method.__doc__ = f"Add ``{name}``.\n\n" + (inspect.getdoc(cls) or inspect.getdoc(cls.__call__) or "")
    return method


for _name, _cls in module_classes().items():
    setattr(Session, method_name(_name), _make_method(_name, _cls))


def session(size: float | list[float] = 50, resolution: float | None = None,
            grid_size: int | list[int] | None = None, seed: int | None = None) -> Session:
    """Start a terrain recipe on a grid: ``size`` (m, or [x, y]) and ``resolution`` (points per
    metre) or ``grid_size`` (points, or [nx, ny]); ``seed`` for reproducible noise."""
    return Session(size=size, resolution=resolution, grid_size=grid_size, seed=seed)


def stub_text() -> str:
    """The type stub of ``Session`` (``terrain_session.pyi``), for completion in editors."""
    lines = ['"""Generated by ``terrain_session.write_stub()`` (do not edit)."""', "",
             "from typing import Any", "", "", "class Session:",
             "    recipe: list[tuple[str, Any]]", "    grid: list[tuple[str, Any]]",
             "    def __init__(self, size: float | list[float] = ..., resolution: float | None = ...,"
             " grid_size: int | list[int] | None = ..., seed: int | None = ...) -> None: ...",
             "    def __enter__(self) -> Session: ...", "    def __exit__(self, *exc: Any) -> None: ...",
             "    def add_module(self, name: str, default: Any = ..., **options: Any) -> Session: ...",
             "    def config(self, name: str, **options: Any) -> Session: ...",
             "    @property", "    def entries(self) -> list[tuple[str, Any]]: ...",
             "    def run(self) -> Session: ...", "    @property", "    def terrain(self) -> Any: ...",
             "    @property", "    def pipe(self) -> dict: ..."]
    for name, cls in sorted(module_classes().items(), key=lambda item: method_name(item[0])):
        arguments = ", ".join(f"{p.name}: Any = {p.default!r}" for p in module_parameters(cls))
        arguments = f", *, {arguments}" if arguments else ""
        lines.append(f"    def {method_name(name)}(self, default: Any = None{arguments}) -> Session:")
        summary = (inspect.getdoc(cls) or "").strip().splitlines()
        lines.append(f'        """{summary[0] if summary else name}"""')
    lines += ["", "", "def session(size: float | list[float] = ..., resolution: float | None = ...,"
              " grid_size: int | list[int] | None = ..., seed: int | None = ...) -> Session: ...", ""]
    return "\n".join(lines)


def write_stub() -> None:
    """Regenerate ``terrain_session.pyi`` after modules change:
    ``python -c "import artificial_terrains.terrain_session as s; s.write_stub()"``."""
    from pathlib import Path

    Path(__file__).with_suffix(".pyi").write_text(stub_text())
