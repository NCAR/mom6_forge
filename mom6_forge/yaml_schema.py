"""YAML recipe schema for Grid, Topo, and VGrid.

Provides schema-discovery functions (what parameters each type accepts) and
``*_from_yaml`` converters (build the object from a dict). CrocoDash recipe.py
imports these so the schema is owned by mom6_forge alongside the objects.

Supported sources / types
-------------------------
Topo sources (``source`` key, calls the matching ``set_<source>`` method):
  flat, from_dataset, depth_via_topog_file, spoon, bowl

VGrid types (``type`` key, calls the matching class method):
  uniform, hyperbolic, from_file

Grid has no ``type`` key; all keys map directly to ``Grid.__init__``.
"""

import inspect
from pathlib import Path
from typing import Any

from mom6_forge.grid import Grid
from mom6_forge.topo import Topo
from mom6_forge.vgrid import VGrid

# Topo set_* methods exposed in the YAML schema; order is significant for docs.
TOPO_YAML_SOURCES = ("flat", "from_dataset", "depth_via_topog_file", "spoon", "bowl")

# VGrid class methods exposed in the YAML schema.
VGRID_YAML_TYPES = ("uniform", "hyperbolic", "from_file")


def _sig_params(obj, skip=("self", "cls")) -> dict[str, Any]:
    """Return {param: default_or_REQUIRED} from a callable's signature.

    VAR_KEYWORD (**kwargs) parameters are omitted because they cannot be
    meaningfully enumerated from the signature alone.
    """
    result = {}
    for name, p in inspect.signature(obj).parameters.items():
        if name in skip or p.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        result[name] = (
            p.default if p.default is not inspect.Parameter.empty else "REQUIRED"
        )
    return result


def topo_sources() -> dict[str, dict[str, Any]]:
    """Return ``{source_name: {param: default_or_REQUIRED}}`` for each Topo source."""
    return {
        name: _sig_params(getattr(Topo, f"set_{name}"))
        for name in TOPO_YAML_SOURCES
        if hasattr(Topo, f"set_{name}")
    }


def vgrid_types() -> dict[str, dict[str, Any]]:
    """Return ``{type_name: {param: default_or_REQUIRED}}`` for each VGrid type.

    The ``name`` parameter is excluded because it is set by the caller from
    the case name.
    """
    return {
        name: _sig_params(getattr(VGrid, name), skip=("cls", "name"))
        for name in VGRID_YAML_TYPES
        if hasattr(VGrid, name)
    }


# ── from_yaml converters ──────────────────────────────────────────────────────


def grid_from_yaml(cfg: dict, name: str = None) -> Grid:
    """Build a :class:`Grid` from a YAML config dict.

    All keys map directly to :class:`Grid` ``__init__`` parameters. ``name``
    in *cfg* is overridden by the *name* argument when provided.

    Parameters
    ----------
    cfg : dict
        ``grid:`` section of the YAML recipe.
    name : str, optional
        Case name; used as the grid name when not set in *cfg*.
    """
    kw = dict(cfg)
    if name:
        kw["name"] = name
    return Grid(**kw)


def topo_from_yaml(cfg: dict, grid: Grid) -> Topo:
    """Build and populate a :class:`Topo` from a YAML config dict.

    *cfg* must contain a ``source`` key naming one of :data:`TOPO_YAML_SOURCES`
    (i.e. the ``set_<source>`` method to call). All other keys (except
    ``min_depth``) are forwarded to that method.

    Parameters
    ----------
    cfg : dict
        ``topo:`` section of the YAML recipe.
    grid : Grid
        The Grid the bathymetry is for.
    """
    kw = dict(cfg)
    source = kw.pop("source")
    min_depth = kw.pop("min_depth")
    topo = Topo(grid, min_depth=min_depth, git=False)
    getattr(topo, f"set_{source}")(**kw)
    return topo


def vgrid_from_yaml(cfg: dict, name: str = None) -> VGrid:
    """Build a :class:`VGrid` from a YAML config dict.

    *cfg* must contain a ``type`` key naming one of :data:`VGRID_YAML_TYPES`.
    All other keys are forwarded to the matching class method.

    Parameters
    ----------
    cfg : dict
        ``vgrid:`` section of the YAML recipe.
    name : str, optional
        Case name; used as the VGrid name when not set in *cfg*.
    """
    kw = dict(cfg)
    vtype = kw.pop("type")
    if name:
        kw.setdefault("name", name)
    return getattr(VGrid, vtype)(**kw)
