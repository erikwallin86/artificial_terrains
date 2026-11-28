# Expose a friendly API to use as a library

"""
Artificial Terrains
===================

Modular, extensible terrain generation library.

"""
import sys
import logging
from importlib.metadata import version as _version, PackageNotFoundError

from . import configs

try:
    __version__ = _version("artificial-terrains")
except PackageNotFoundError:  # e.g. used from a source checkout without install
    __version__ = "unknown"

from .terrain_session import Session, session  # noqa: E402  (each module a method)

__all__ = ["configs", "session", "Session"]

_last_pipe = {}


def run(modules, save_dir="", logger=None, general_kwargs=None, pipe=None,
        verbose=False):
    """
    Run a list of (name, options) modules just like the CLI script.
    Example:
        run([("Basic", {}), ("WeightedSum", {})])
    """

    global _last_pipe

    if logger is None:
        # Always use the same base logger name
        logger = logging.getLogger("artificial_terrains")
        # Essentially turn of logging by default
        logger.setLevel(logging.CRITICAL)

    if verbose:
        # Clear any logger to avoid doubles
        logger.handlers.clear()

        # Add a logger printing to stdout
        handler = logging.StreamHandler(sys.stdout)
        # formatter = logging.Formatter("%(levelname)s: %(message)s")
        # handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    if general_kwargs is None:
        general_kwargs = {}

    if pipe is None:
        pipe = {
            'size': 50,
            'resolution': 2,
            'extent': [-25, 25, -25, 25],
            'call_number': 0,
            'call_total': 1,
            # Fresh lists each run, as the CLI: many modules have mutable default
            # lists, which must not become the pipe's
            'terrain_prim': [],
            'terrain_temp': [],
        }

    # from modules.modules import MODULES
    from artificial_terrains.modules.modules import MODULES
    # Build module objects
    list_of_modules_kwargs_tuples = []
    for module, options in modules:
        if module is None:
            continue
        module_class = MODULES[module]
        module_obj = module_class(save_dir, logger)
        if isinstance(options, dict):
            kwargs = options
        elif options is None:
            kwargs = {}
        else:
            kwargs = {'default': options}
        kwargs = {**general_kwargs, **kwargs}
        module_obj.module_kwargs = kwargs.copy()
        list_of_modules_kwargs_tuples.append((module_obj, kwargs))

    # Run recursively
    from .generate_terrain import recursive_module_call
    last_pipe = recursive_module_call(
        list_of_modules_kwargs_tuples, pipe=pipe, logger=logger)

    # Store last_pipe globally
    _last_pipe = last_pipe


def get_terrain():
    """Return the last terrain of the last run: the primary list's, else the temporary one's."""

    terrains = get_terrains()
    return terrains[-1] if terrains else None


def get_terrains():
    """Return the terrains of the last run: the primary list if not empty, else the temporary one."""

    for key in ('terrain_prim', 'terrain_temp'):
        if _last_pipe.get(key):
            return _last_pipe[key]
    return None
